"""What Simplify must produce: the normal form, and the command's contract.

Each case is written as a user would type it and checked against the text the
worksheet would show. Cases are inline rather than in a corpus file so that a failure
names the mathematics involved.

This file covers what Simplify itself does: numbers, polynomials and rational
functions, the normal form of sums and quotients, the domains that license a rewrite,
absolute values, trigonometry, logarithms and the branch setting, substitution, and the
general contract. Every node kind and builtin survives simplification. Answers
round-trip through printing, and ordinary simplified values stay unchanged on a
second Simplify. Other areas have their own files:
`test_integrate.py`, `test_calculus.py`, `test_matrices.py`, `test_logic.py` (relations,
logic, conditionals), `test_approximate.py` (precision modes) and `test_functions.py`
(special values and named functions). Their case lists are imported here only for the
fixed-point check.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from dataclasses import replace

import pytest
import sympy as sp
from sexpr import to_sexpr
from simplifying import COMPLEX_X, POSITIVE_X, declared, declaring, parse, simp
from test_approximate import APPROXIMATED
from test_calculus import CALCULUS, INFINITE_SUMS
from test_functions import INDICATOR_AND_NORMAL, SPECIAL
from test_idempotence import ANSWERS as DEFAULT_ANSWERS
from test_logic import CONDITIONALS, LOGIC, TRUTH_TABLES
from test_matrices import (
    DECOMPOSITION,
    GENERATED,
    ITERATION,
    LINEAR_ALGEBRA,
    NUMBER_THEORY,
    SELECTED,
    STATISTICS,
    STRUCTURE,
    VECTOR_CALCULUS,
    VECTORS,
)

from rederive.engine import pipeline, printer, sealing, surds
from rederive.engine.computing import (
    Context,
    approx,
    from_sympy,
    simplify,
    to_sympy,
)
from rederive.engine.conjugates import conjugates
from rederive.engine.context import (
    Angle,
    Branch,
    Definition,
    Direction,
    Notation,
    Precision,
    TrigPower,
)
from rederive.engine.generators import squares_reduced
from rederive.engine.normal import _arithmetic, normal_form
from rederive.engine.reach import expands_within_reach, explodes
from rederive.engine.signs import real_where_defined
from rederive.model.expr import Kind
from rederive.syntax import ParseState, VariableDeclaration, parse_expression
from rederive.syntax.names import BUILTIN_FUNCTIONS


# -- numbers, polynomials and rational functions ------------------------------

ARITHMETIC = [
    ("1/2 + 1/6", "2/3"),
    ("22% + 36%", "29/50"),
    ("(7/8)^2", "49/64"),
    ("5^99", str(5**99)),
    ("54!", str(math.factorial(54))),
    ("2*y*3", "6*y"),
    ("x^2*y*x", "x^3*y"),
    ("3*x + 7 + x", "4*x + 7"),
    ("(3*x*y^3)^2", "9*x^2*y^6"),
    ("x - x", "0"),
    ("x/x", "1"),
    ("x^0", "1"),
    ("0^0", "1"),
    ("MOD(2^100, 7)", "2"),
    ("GCD(12, 18, 27)", "3"),
    # GCD of non-numbers stays unevaluated. Checked against the original, which writes
    # the arguments least main first.
    ("GCD(m, n)", "GCD(n, m)"),
    ("GCD(6, 4, m)", "GCD(2, m)"),
    ("GCD(m, 0)", "ABS(m)"),
    ("LCM(m, n)", "ABS(m*n)/GCD(n, m)"),
    ("LCM(m, 2)", "2*ABS(m)/GCD(2, m)"),
    ("LCM(x, x^2)", "x^2*ABS(x)/GCD(x, x^2)"),
]

RATIONAL = [
    ("(x^2 + 2*x*y + y^2)/(x^2 - y^2)", "(x + y)/(x - y)"),
    ("(x + 1)^2 - x^2", "2*x + 1"),
    ("2*x/(x^2 - 1) - 1/(x - 1)", "1/(x + 1)"),
    # Difference of squares, found by multiplying out the product. Expanding the
    # power as well would produce a hundred terms, slowly.
    ("x^2 - (x + (y+1)^50)*(x - (y+1)^50)", "(y + 1)^100"),
    (
        "a^3/((a-b)*(a-c)) + b^3/((b-c)*(b-a)) + c^3/((c-a)*(c-b))",
        "a + b + c",
    ),
]

RADICALS = [
    ("SQRT(8)", "2*SQRT(2)"),
    ("SQRT(1/12)", "SQRT(3)/6"),
    # A higher root of a fraction stays one where rationalizing would raise the
    # denominator to a high power: not `1075000000000^(1/12)/10` (Hawaii 9.5).
    ("(43/40)^(1/12)", "(43/40)^(1/12)"),
    ("1.075^(1/12)", "(43/40)^(1/12)"),
    ("(1/40)^(1/12)", "1/40^(1/12)"),
    ("(2/3)^(1/4)", "54^(1/4)/3"),
    ("SQRT(2)*SQRT(3)", "SQRT(6)"),
    ("(1 + 2^(1/3))^3", "3*2^(2/3) + 3*2^(1/3) + 3"),
    ("EXPAND((SQRT(2) + 1)^3)", "5*SQRT(2) + 7"),
    ("EXPAND((1 + 2^(1/3))^3)", "3*2^(2/3) + 3*2^(1/3) + 3"),
    # The factors with `#i` are multiplied together, and a real one stays a factor.
    ("(2 + #i)^3", "2 + 11*#i"),
    ("(2 - #i)^2", "3 - 4*#i"),
    ("(1 + #i)*(SQRT(2) + SQRT(2)*#i)*x", "2*SQRT(2)*#i*x"),
    ("(1 + #i)/(1 - #i)*x", "#i*x"),
    ("SQRT(5)*(2 + #i)*x/5", "SQRT(5)*(2 + #i)*x/5"),
    ("x*(#i*a + #i*b)", "#i*x*(a + b)"),
    ("#i*z*(#i*b + 2*#i)", "-z*(b + 2)"),
    ("#i*a - #i*b", "#i*(a - b)"),
    # A power with a transcendental or a variable is not multiplied out.
    ("(1 + pi)^2", "(pi + 1)^2"),
    ("(x + SQRT(2))^2", "(x + SQRT(2))^2"),
    ("(x + 1)^5", "(x + 1)^5"),
]

#: Numbers built from square roots, which have one writing: a sum of rationals times
#: square roots of square-free integers, whatever its length (see `surds`).
SURDS = [
    # Products and powers are multiplied out.
    ("(1 + SQRT(2))*(1 + SQRT(3))", "SQRT(6) + SQRT(3) + SQRT(2) + 1"),
    ("SQRT(2)*(SQRT(2) - 1)", "2 - SQRT(2)"),
    ("(1 + SQRT(2))^2", "2*SQRT(2) + 3"),
    ("(1 + SQRT(2))^5", "29*SQRT(2) + 41"),
    ("(SQRT(2) + SQRT(3) + SQRT(5))^4", "56*SQRT(15) + 64*SQRT(10) + 80*SQRT(6) + 224"),
    # A value of hundreds of digits keeps its power.
    ("(1 + SQRT(2))^1000", "(SQRT(2) + 1)^1000"),
    # Denominators are rational.
    ("1/(SQRT(5) - 1)", "SQRT(5)/4 + 1/4"),
    ("1/(1 + SQRT(2) + SQRT(3))", "SQRT(2)/4 - SQRT(6)/4 + 1/2"),
    ("SQRT(2)/(SQRT(2) + 1)", "2 - SQRT(2)"),
    ("1/(1 + SQRT(2))^2", "3 - 2*SQRT(2)"),
    ("(1 + SQRT(2))^(-3)", "5*SQRT(2) - 7"),
    ("1/(2^(1/4) + 1)", "2^(3/4) + 2^(1/4) - SQRT(2) - 1"),
    # But for an odd root, below the line or in a product.
    ("1/(2^(1/3) + 1)", "1/(2^(1/3) + 1)"),
    ("(2^(1/3) + 1)*(3^(1/3) + 1)", "(2^(1/3) + 1)*(3^(1/3) + 1)"),
    ("5^(1/3)/(SQRT(2) + 1)", "5^(1/3)*(SQRT(2) - 1)"),
    # A root is denested where its value is such a sum.
    ("SQRT(4 - 2*SQRT(3))", "SQRT(3) - 1"),
    ("SQRT(5 + 2*SQRT(6))", "SQRT(3) + SQRT(2)"),
    ("SQRT(2 + SQRT(3))", "SQRT(6)/2 + SQRT(2)/2"),
    ("SQRT(4 + SQRT(15))", "SQRT(10)/2 + SQRT(6)/2"),
    ("SQRT(1 + SQRT(2))", "SQRT(SQRT(2) + 1)"),
    # So is an odd root, for which `2 + SQRT(5)` is the cube of the golden ratio and `5 +
    # 3*SQRT(3)` half that of `1 + SQRT(3)`.
    ("(243*SQRT(5) - 294*SQRT(3))^(1/3)", "3*SQRT(5) - 2*SQRT(3)"),
    ("(10 + 6*SQRT(3))^(1/3)", "SQRT(3) + 1"),
    ("(2 + SQRT(5))^(1/3)", "SQRT(5)/2 + 1/2"),
    ("(3*SQRT(3) + 5)^(1/3)", "2^(2/3)*(SQRT(3) + 1)/2"),
    ("(1 + SQRT(2))^(1/3)", "(SQRT(2) + 1)^(1/3)"),
    # A root of a sum that is left stands alone in its term.
    ("1/SQRT(1 + SQRT(2))", "SQRT(SQRT(2) - 1)"),
    ("(1 + SQRT(2))*SQRT(1 + SQRT(2))", "SQRT(5*SQRT(2) + 7)"),
    (
        "SQRT(1 + SQRT(2))*SQRT(1 + SQRT(3))",
        "SQRT(SQRT(6) + SQRT(3) + SQRT(2) + 1)",
    ),
    ("SQRT(SQRT(2) + 2 + 2*SQRT(1 + SQRT(2)))", "SQRT(SQRT(2) + 1) + 1"),
    # Roots nested too deep for that stay as they are.
    (
        "1/SQRT(2 + SQRT(2 + SQRT(2 + SQRT(2 + SQRT(2)))))",
        "1/SQRT(SQRT(SQRT(SQRT(SQRT(2) + 2) + 2) + 2) + 2)",
    ),
    # The quotient from 3.8 p.47. None of the four roots simplifies on its own, but
    # the numerator is `(SQRT(3) + 1)^(3/2)` and the denominator twice that.
    ("(SQRT(SQRT(3) + 1) + SQRT(3*SQRT(3) + 3))/SQRT(24*SQRT(3) + 40)", "1/2"),
    (
        "SQRT(3)*(SQRT(SQRT(3) + 1) + SQRT(3*SQRT(3) + 3))/SQRT(24*SQRT(3) + 40)",
        "SQRT(3)/2",
    ),
    (
        "(SQRT(SQRT(3) + 1) + SQRT(3*SQRT(3) + 3))^2/SQRT(24*SQRT(3) + 40)",
        "SQRT(2)*SQRT(3*SQRT(3) + 5)/2",
    ),
    # In a product with anything else the numbers are one factor, over one denominator.
    ("x*(1 + SQRT(2))*(1 + SQRT(3))", "(SQRT(6) + SQRT(3) + SQRT(2) + 1)*x"),
    ("x/(SQRT(5) - 1)", "(SQRT(5) + 1)*x/4"),
    ("2*(SQRT(2) + 1)*x", "2*(SQRT(2) + 1)*x"),
    ("pi/(SQRT(5) - 1)", "pi*(SQRT(5) + 1)/4"),
    ("(1 + SQRT(2))^5*x", "(29*SQRT(2) + 41)*x"),
    ("x*SQRT(2 + SQRT(3))", "(SQRT(6) + SQRT(2))*x/2"),
    ("x*(SQRT(SQRT(3) + 1) + SQRT(3*SQRT(3) + 3))/SQRT(24*SQRT(3) + 40)", "x/2"),
    # A quotient of polynomials over them cancels.
    ("(x^2 - 2)/(x - SQRT(2))", "x + SQRT(2)"),
    ("(x^2 - 2)/(x^2 - 2*SQRT(2)*x + 2)", "(x + SQRT(2))/(x - SQRT(2))"),
    # The powers of one unit have one base, the least unit above 1.
    ("(12*SQRT(2) + 17)^n", "(SQRT(2) + 1)^(4*n)"),
    ("(SQRT(2) - 1)^n", "(SQRT(2) + 1)^(-n)"),
    ("(SQRT(5)/2 + 3/2)^n", "(SQRT(5)/2 + 1/2)^(2*n)"),
    ("(2*SQRT(6) + 5)^n", "(2*SQRT(6) + 5)^n"),
    ("(12*SQRT(2) + 17)^n - (SQRT(2) + 1)^(4*n)", "0"),
    ("(12*SQRT(2) + 17)^n + (SQRT(2) + 1)^(4*n)", "2*(SQRT(2) + 1)^(4*n)"),
    (
        "(SQRT(2) - 1)^(4*n)*(3/4 - SQRT(2)/2) "
        "+ (SQRT(2) + 1)^(-4*n)*(SQRT(2)/2 - 3/4)",
        "0",
    ),
]

COMBINATORIAL = [
    ("(3/2)!", "3*SQRT(pi)/4"),
    ("GAMMA(1/2)", "SQRT(pi)"),
    # A factorial of a fraction is taken by `x! = x*(x - 1)!` to one of a number in (0,
    # 1), from either side, as Derive 6.10 does.
    ("2.75!", "77*(3/4)!/16"),
    ("GAMMA(15/4)", "77*(3/4)!/16"),
    ("(-1/4)!", "4*(3/4)!/3"),
    ("(-11/4)!", "64*(1/4)!/21"),
    ("(7/3)!", "28*(1/3)!/9"),
    ("0.25!", "(1/4)!"),
    ("(11/4)! + (3/4)!", "93*(3/4)!/16"),
    ("(11/4)!/(7/4)!", "11/4"),
    ("(10^4/3)!/(10^4/3 - 1)!", "10000/3"),
    # A shift of too many factors is left as written, as Derive leaves `(10^6/3)!`.
    ("(10^6/3)!", "(1000000/3)!"),
    ("(n + 2)!/(n - 1)!", "n*(n + 1)*(n + 2)"),
    ("COMB(5, 2)", "10"),
    ("PERM(5, 2)", "20"),
    # Both functions reduce to ratios of factorials.
    # `COMB(x, 2)` is `x!/(2*(x - 2)!)`, which cancels to `x*(x - 1)/2`.
    ("COMB(x, 2)", "x*(x - 1)/2"),
    ("PERM(x, 2)", "x*(x - 1)"),
    # Factorials beside powers of one base are reduced with the powers combined, which
    # the power rules do only later. Hawaii's 10.2 checks the derivative so.
    ("(k + 1)*k!*(1 - x)^(-k - 1)/(1 - x)", "(1 - x)^(-k - 2)*(k + 1)!"),
    ("DIF((1 - x)^(-k - 1)*k!, x)", "(1 - x)^(-k - 2)*(k + 1)!"),
    ("DIF((1 - x)^(-k - 1)*k!, x) - (1 - x)^(-k - 2)*(k + 1)!", "0"),
    ("n*n!*x^n/x", "n*x^(n - 1)*n!"),
    # Inside an unevaluated head, `COMB` is kept. Rewritten as factorials of the
    # index, sympy's search for a closed form of the sum never returns.
    (
        "SUM(COMB(n, k)*LN(k + 1), k, 0, n)",
        "SUM(COMB(n, k)*LN(k + 1), k, 0, n)",
    ),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    ARITHMETIC + RATIONAL + RADICALS + SURDS + COMBINATORIAL,
    ids=str,
)
def test_numbers_and_algebra(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize("text", [text for text, _ in SURDS], ids=str)
def test_a_number_over_roots_keeps_its_value(text):
    point = {"x": sp.Rational(-7, 3), "n": sp.Rational(5, 4)}

    def value(node):
        expression = to_sympy(node)
        return expression.subs({s: point[s.name] for s in expression.free_symbols})

    before, after = value(parse(text)), value(simplify(parse(text), Context()).node)
    assert abs(sp.N(before - after, 30)) < 1e-9 * max(1, abs(sp.N(before, 30)))


def test_a_terms_surd_coefficient_is_rationalized_beside_other_terms():
    # Each term's numeric coefficient is rationalized as the term alone would be,
    # without putting the sum over one denominator.
    assert simp("x/(SQRT(2) + 1) + y") == "(SQRT(2) - 1)*x + y"
    assert simp("SQRT(2)/(SQRT(2) - 1)*x^2 + x") == "(SQRT(2) + 2)*x^2 + x"
    assert (
        simp(
            "(SQRT(5) + 3)*(SQRT(5)/2 + 1/2)^n/(SQRT(5) + 5)"
            " - (SQRT(5) - 5)*(-1)^n*(SQRT(5)/2 - 1/2)^n/10"
        )
        == "(5 - SQRT(5))*(1/2 - SQRT(5)/2)^n/10 + (SQRT(5) + 5)*(SQRT(5)/2 + 1/2)^n/10"
    )


def test_a_polynomial_is_not_factored():
    # Factoring is the Factor command's job. Simplify leaves the sum alone even
    # though the product is shorter.
    assert simp("x^2 + 2*x") == "x^2 + 2*x"


@pytest.mark.parametrize(
    "text",
    [
        "x^2 + 2*x",
        "(x + 1)^3*(y - 2)",
        "(2*x + 4)*(x - 1)",
        "3*x^2*y - x*y^2 + 7",
        "(x - y)^2 - (x + y)^2",
        "(a + b)*(a - b)*(a^2 + b^2)",
        "x*(x + 1)*(x + 2) - x^3",
        "-(x + 1)*(1 - x)",
        "(v + w + x + y + z)^60",
    ],
)
@pytest.mark.parametrize(
    "context",
    [Context(), POSITIVE_X, Context().with_precision(Precision.APPROXIMATE)],
    ids=["exact", "declared", "approximate"],
)
def test_a_polynomial_with_integer_coefficients_needs_only_its_normal_form(
    text, context, monkeypatch
):
    """Simplify takes such a polynomial through the normal form alone, a program's
    values often being polynomials: every other step leaves it as it is."""
    alone = simp(text, context)
    monkeypatch.setattr(pipeline, "_plain_polynomial_form", lambda *_: None)
    assert simp(text, context) == alone


def test_a_polynomial_with_fractions_may_go_over_one_denominator():
    assert simp("(1 - x^2)*(105*x^2/2 - 15/2)") == "15*(1 - x^2)*(7*x^2 - 1)/2"


def test_a_high_power_of_a_sum_is_not_multiplied_out_to_be_thrown_away():
    # Derive returns both unchanged, instantly. Expanded, the sixtieth power has
    # six hundred thousand terms that no rewrite keeps, so the expansion's size is
    # estimated first and the expansion is declined. The ratio covers `cancel`,
    # which is tried on quotients but must not be at this size.
    assert simp("(v + w + x + y + z)^60") == "(x + y + z + v + w)^60"
    assert simp("(v + w + x + y + z)^60/q") == "(x + y + z + v + w)^60/q"


# -- the normal form ----------------------------------------------------------

#: All checked against the original. A sum is written as a rational function of its
#: most main variable; a product or power that is not itself a sum is left as written.
#:
#: Terms and term order match the original. The order list decides both which sums
#: get multiplied out and which term leads; these cases are about the former, i.e.
#: what stays folded because the primary variable is not in it.
NORMAL_FORM = [
    # A sum in the primary variable is multiplied out however long it gets; a term
    # free of it is not touched.
    ("(x + 1)^9 + y", "x^9 + 9*x^8 + 36*x^7 + 84*x^6 + 126*x^5 + 126*x^4 "
                      "+ 84*x^3 + 36*x^2 + 9*x + y + 1"),
    ("(y + 1)^9 + x", "x + (y + 1)^9"),
    ("(x + 1)^2 + y", "x^2 + 2*x + y + 1"),
    # Not a sum, so nothing happens - this is not a wholesale expansion.
    ("(x + 1)^9", "(x + 1)^9"),
    ("2*x*(x - 3)^2", "2*x*(x - 3)^2"),
    ("(x + 1)*(y + 1)", "(x + 1)*(y + 1)"),
    ("(x + 1)*(x + 2)", "(x + 1)*(x + 2)"),
    ("(x + y)^2", "(x + y)^2"),
    ("(x + 1)^2/y", "(x + 1)^2/y"),
    # Calls whose arguments are the same polynomial written two ways cancel.
    ("#e^(2*x*(y + 1) + y) - #e^(2*x*y + 2*x + y)", "0"),
    ("SIN(2*x*(y + 1)) - SIN(2*x*y + 2*x)", "0"),
    # The rule applies wherever the sum appears: in a product, a power, a function
    # argument, a denominator, a vector element.
    ("z*((x + 1)^2 + y)", "z*(x^2 + 2*x + y + 1)"),
    ("((x + 1)^2 + y)^2", "(x^2 + 2*x + y + 1)^2"),
    ("SIN((x + 1)^2 + y)", "SIN(x^2 + 2*x + y + 1)"),
    ("1/((x + 1)^2 + y)", "1/(x^2 + 2*x + y + 1)"),
    ("1/((y + 1)^2 + x)", "1/(x + (y + 1)^2)"),
    ("[(x + 1)^2 + y, (y + 1)^2 + x]", "[x^2 + 2*x + y + 1, x + (y + 1)^2]"),
    # A non-integer exponent can't be expanded, but the power still involves `x`,
    # so it leads the `y`.
    ("(x + 1)^n + y", "(x + 1)^n + y"),
    # Coefficients are opaque: the part free of `x` is one quantity, so the answer
    # is in powers of `2*y + 1`, not `y`. The term free of `x` is then written about
    # `y`, its own primary variable.
    ("(x + 2*y + 1)^3 + z", "x^3 + 3*x^2*(2*y + 1) + 3*x*(2*y + 1)^2 "
                            "+ 8*y^3 + 12*y^2 + 6*y + z + 1"),
    # The coefficients of x and x^2 both have primitive brackets.
    ("((x + 1)^2 + y)^2 + z", "x^4 + 4*x^3 + 2*x^2*(y + 3) + 4*x*(y + 1) "
                              "+ y^2 + 2*y + z + 1"),
    ("x*((y + 1)^2 + z) + w", "x*(y^2 + 2*y + z + 1) + w"),
    # Off the order list, variables order among themselves alphabetically.
    ("(a + 1)^2 + b", "a^2 + 2*a + b + 1"),
    ("(b + 1)^2 + a", "a + (b + 1)^2"),
    ("(5x - 3x + 1)^7 - x", "128*x^7 + 448*x^6 + 672*x^5 + 560*x^4 "
                            "+ 280*x^3 + 84*x^2 + 13*x + 1"),
]


@pytest.mark.parametrize(("text", "expected"), NORMAL_FORM, ids=str)
def test_a_sum_is_written_about_its_primary_variable(text, expected):
    assert simp(text) == expected


#: The rational half of the same rule, also checked against the original. Terms with
#: the primary variable go over a common denominator, and long division extracts the
#: polynomial part, leaving a proper fraction.
RATIONAL_FORM = [
    ("1/(x + 1) + 1/(x + 2) + y", "y + (2*x + 3)/((x + 1)*(x + 2))"),
    ("1/(x + 1)^2 + 1/(x + 1) + y", "y + (x + 2)/(x + 1)^2"),
    ("y/(x + 1) + z/(x + 1)", "(y + z)/(x + 1)"),
    ("(x^3 + 1)/(x + 2) + y", "x^2 - 2*x + y - 7/(x + 2) + 4"),
    ("x/(x + 1) + y", "y - 1/(x + 1) + 1"),
    ("x^2 + 1/(x + 1) + y", "x^2 + y + 1/(x + 1)"),
    # The denominator keeps its written shape: Derive leaves the two factors rather
    # than multiplying out a quartic. Derive writes the numerator as
    # `2*(x^2 + y^2 + 18)`, a form we can't represent - see
    # `test_a_numeric_factor_stays_among_the_terms_it_divides`.
    ("1/(9 + x^2 + (y - 3)^2) + 1/(9 + x^2 + (y + 3)^2)",
     "2*(x^2 + y^2 + 18)/((x^2 + y^2 + 6*y + 18)*(x^2 + y^2 - 6*y + 18))"),
    # A denominator free of the primary variable is part of a coefficient, so it
    # is combined only when several terms share it.
    ("x/y + z", "x/y + z"),
    ("1/y + z", "1/y + z"),
    ("(x + 1)^2/y + z", "(x^2 + 2*x + y*z + 1)/y"),
    ("x/y + x/z", "x*(1/y + 1/z)"),
    ("x/(y + 1) + x/(y + 2)", "x*(2*y + 3)/((y + 1)*(y + 2))"),
]


@pytest.mark.parametrize(("text", "expected"), RATIONAL_FORM, ids=str)
def test_a_sum_of_ratios_is_written_over_one_denominator(text, expected):
    assert simp(text) == expected


def test_a_shared_denominator_is_the_least_common_one():
    # Denominators that share a factor are not just multiplied together.
    assert (
        simp("x/(a^2 + 2*a + 1) + y/(a^2 + 2*a + 1) + 1/(a + 1)")
        == "(x + y + a + 1)/(a + 1)^2"
    )
    assert simp("x/(b^2 - 1) + y/(b^2 - 1) + z/(b + 1)") == "(x + y + z*(b - 1))/(b^2 - 1)"
    assert simp("TAYLOR(ATAN(x), x, a, 2)") == (
        "(a^4*ATAN(a) + 2*a^2*ATAN(a) + ATAN(a) - a*x^2 + x*(3*a^2 + 1) - 2*a^3 - a)"
        "/(a^2 + 1)^2"
    )


#: A quotient's numerator has its common factor pulled out, as Derive's gcd leaves
#: it. Checked against the original.
NUMERATOR_CONTENT = [
    ("(x^2 + x)/n", "x*(x + 1)/n"),
    ("(a x + a y)/z", "a*(x + y)/z"),
    ("(x y + x)/z", "x*(y + 1)/z"),
    ("(n^2 + n)/(x + 1)", "n*(n + 1)/(x + 1)"),
    ("(x^2 + x)/(2 y)", "x*(x + 1)/(2*y)"),
    # A number common to the terms goes in front too (Derive), with its sign, and
    # combines with the denominator's content and any coefficient into one number.
    ("(4*x + 6)/(x^2 + 1)", "2*(2*x + 3)/(x^2 + 1)"),
    ("(2*x + 2)/y", "2*(x + 1)/y"),
    ("(-2*x - 4)/(x^2 + 1)", "-2*(x + 2)/(x^2 + 1)"),
    ("(2 - 4*x)/(x^2 + 1)", "2*(1 - 2*x)/(x^2 + 1)"),
    # A negative number beside a lone sum gives its sign to the sum.
    ("-(2*x^2 - a^2)/(x*SQRT(x^2 - a^2))", "(a^2 - 2*x^2)/(x*SQRT(x^2 - a^2))"),
    ("-(2*ATAN(1/y) - 2*ATAN(3/y))/SQRT(y)", "2*(ATAN(3/y) - ATAN(1/y))/SQRT(y)"),
    ("(4*x + 6)/(4*x^2 + 8)", "(2*x + 3)/(2*(x^2 + 2))"),
    ("(4*x + 6)/(3*x^2 + 3)", "2*(2*x + 3)/(3*(x^2 + 1))"),
    ("(4*x + 6)/(4*y)", "(2*x + 3)/(2*y)"),
    ("(x/2 + 1/3)/(x^2 + 1)", "(3*x + 2)/(6*(x^2 + 1))"),
    ("(2*a*x + 4*a)/(x^2 + 1)", "2*a*(x + 2)/(x^2 + 1)"),
    ("(2 x y + 2 y)/z", "2*y*(x + 1)/z"),
    ("(2*x + 2)^2/y", "4*(x + 1)^2/y"),
    ("(2*x + 2)*(3*y + 3)/z", "6*(x + 1)*(y + 1)/z"),
    ("(x^2 + 2*x)/(x + 1)", "x*(x + 2)/(x + 1)"),
    # A common factor, not a factorization: these terms share nothing, and Derive
    # prints them as they are.
    ("(x^2 - 1)/(y + 1)", "(x^2 - 1)/(y + 1)"),
    ("(x^2 + 2 x + 1)/y", "(x^2 + 2*x + 1)/y"),
    # Without a quotient, a polynomial keeps its terms (Derive).
    ("x^2 + x", "x^2 + x"),
    ("4*x + 6", "4*x + 6"),
    ("2*x^2 + 4*x", "2*x^2 + 4*x"),
    ("6*x^2 + 4*x + 2", "6*x^2 + 4*x + 2"),
]


@pytest.mark.parametrize(("text", "expected"), NUMERATOR_CONTENT, ids=str)
def test_a_quotient_carries_its_numerator_s_common_factor_outside(text, expected):
    assert simp(text) == expected


#: A number common to a numerator and a denominator sum cancels, as the gcd over the
#: rationals leaves it (Derive), and so does a constant such as `pi`. A denominator sum
#: has its numeric content, and the sign of an all-negative sum, taken out in front
#: (Derive).
CANCELLED_CONTENT = [
    ("(2*x + 2)/(2*x^2 + 4)", "(x + 1)/(x^2 + 2)"),
    ("(2*x + 2)/(4*x^2 + 8)", "(x + 1)/(2*(x^2 + 2))"),
    ("2/(2*x^2 + 4)", "1/(x^2 + 2)"),
    ("4*x/(2*x + 2)^2", "x/(x + 1)^2"),
    ("(3 - 4*x)/(2*x^2 + 2)", "(3 - 4*x)/(2*(x^2 + 1))"),
    ("x/(2*x + 2)", "x/(2*(x + 1))"),
    ("1/(2*x + 2)", "1/(2*(x + 1))"),
    ("y/(2*x + 2)^2", "y/(4*(x + 1)^2)"),
    ("y/(-x - 1)", "-y/(x + 1)"),
    ("1/(-2*x - 2)", "-1/(2*(x + 1))"),
    ("(x/2 + 1)/(3*x + 3)", "(x + 2)/(6*(x + 1))"),
    ("(pi - pi*ERF(z))/pi", "1 - ERF(z)"),
    ("(#e*x + #e)/#e", "x + 1"),
    ("(SQRT(2)*x + SQRT(2))/SQRT(2)", "x + 1"),
    ("(SQRT(2)*x + SQRT(2))/(2*SQRT(2))", "x/2 + 1/2"),
    ("SQRT(3)*(SQRT(3)*x + SQRT(3)*y)", "3*x + 3*y"),
    ("(x + 1)/pi", "(x + 1)/pi"),
    # Over a numeric denominator, a numerator sum's integer content cancels as far as
    # the denominator allows, beside another factor too (NUMBER.MTH's EULER_POLY).
    ("(x - 1)*(6*x^2 + 12*x)/6", "(x - 1)*(x^2 + 2*x)"),
    ("(x - 1)*(2*x + 4)/6", "(x - 1)*(x + 2)/3"),
    # A number with constants cancels as a quotient of polynomials in them, but isn't
    # put over a denominator when nothing cancels.
    ("4*#e*pi^2/(4*pi^2 + 1) + #e/(4*pi^2 + 1) - 1", "#e - 1"),
    ("(pi*#e + pi)/(#e + 1)", "pi"),
    ("pi/2 + 1/2", "pi/2 + 1/2"),
    ("1/pi + 1/(pi + 1)", "1/pi + 1/(pi + 1)"),
]


@pytest.mark.parametrize(("text", "expected"), CANCELLED_CONTENT, ids=str)
def test_a_number_common_to_numerator_and_denominator_cancels(text, expected):
    assert simp(text) == expected


#: A lone sum has rational rows. A bracket beside another factor
#: is primitive, with a single scale for the entire product.
COEFFICIENTS = [
    ("(m^2 + m + 2)*(m - 1)!/2", "(m^2 + m + 2)*(m - 1)!/2"),
    ("(n^2 + n)/2", "n^2/2 + n/2"),
    ("x*(x - 1)/2", "x*(x - 1)/2"),
    ("z*(x + y)/2", "z*(x + y)/2"),
    # An integer factor in front is not a denominator and stays.
    ("6*a*b*(a*x + b*y)", "6*a*b*(a*x + b*y)"),
    # The reverse doesn't happen: terms with their own denominators are never
    # gathered over a common one. All three come from the original.
    ("x^2/6 + x/2", "x^2/6 + x/2"),
    ("x^10/2 - x^9/3 + x/6", "x^10/2 - x^9/3 + x/6"),
    ("1/2 + SIN(x)/2", "SIN(x)/2 + 1/2"),
]


@pytest.mark.parametrize(("text", "expected"), COEFFICIENTS, ids=str)
def test_a_product_carries_the_content_of_its_brackets(text, expected):
    assert simp(text) == expected


def test_a_sum_over_two_powers_of_one_thing_is_written_over_the_higher():
    """The lower power divides the higher, so the sum becomes one ratio.

    All four match the original. This matters for derivatives: sympy differentiates
    a quotient into a sum over two powers of the denominator, where the original
    writes one ratio, whose numerator (`1` in the first case) is often the point.

    Fractional powers of a composite base share a column when the exponents
    differ by integers. A square root and an integer power occupy separate
    columns in the last two examples. The original also leaves
    the first case's sum alone if typed directly - the expression has two fixed points,
    and this test follows the original's answer for the question asked.
    """
    assert simp("DIF(x/SQRT(1 - x^2), x)") == "1/(1 - x^2)^(3/2)"
    assert simp("DIF(x^3/SQRT(x^2 + 1), x)") == "x^2*(2*x^2 + 3)/(x^2 + 1)^(3/2)"
    assert simp("1/(x + 1)^(3/2) + 1/SQRT(x + 1)") == "(x + 2)/(x + 1)^(3/2)"
    assert simp("x/SQRT(x + 1) + 1/(x + 1)") == "x/SQRT(x + 1) + 1/(x + 1)"
    assert simp("1/SQRT(x + 1) + 1/(x + 1)") == "1/SQRT(x + 1) + 1/(x + 1)"


def test_no_denominator_carries_a_denominator_of_its_own():
    """A compound fraction is cleared however long that makes it.

    The original gives `a/(x^2 + a^2)` for `DIF(ATAN(x/a), x)`, sympy gives
    `1/(a + x^2/a)`. Both have the same operation count, so the rule can't be
    a count; the original just never writes nested denominators.
    """
    assert simp("DIF(ATAN(x/a), x)") == "a/(x^2 + a^2)"
    assert simp("1/(1 + 1/x)") == "x/(x + 1)"


def test_the_order_list_decides_what_gets_multiplied_out():
    """The order list picks the primary variable, so the same entry expands
    under one order and stays as written under another."""
    assert simp("(x + 1)^9 + y", Context(order=("x", "y", "z"))).startswith("x^9")
    assert simp("(x + 1)^9 + y", Context(order=("y", "x", "z"))) == "y + (x + 1)^9"


#: What stands under roots is a polynomial variable in its least root: `x` is `t^2` and
#: `SQRT(x)` is `t`. Sums and quotients are written as those of `t` are.
OVER_ROOTS = [
    # A quotient cancels, below the line and above it.
    ("(x - 1)/(x^(1/3) - 1)", "x^(2/3) + x^(1/3) + 1"),
    ("(x - SQRT(x))/(x - 1)", "SQRT(x)/(SQRT(x) + 1)"),
    ("(x*SQRT(y) + y)/(x + SQRT(y))", "SQRT(y)"),
    ("x*(-(x + SQRT(y))/y - x/y)/(y*(x*(x + SQRT(y))/y^2 - x/(2*y^(3/2))))", "-2"),
    ("(x - 2)/(SQRT(x) - SQRT(2))", "SQRT(x) + SQRT(2)"),
    ("(SQRT(x) + x)/x^2", "(SQRT(x) + 1)/x^(3/2)"),
    ("(x^(5/2) + x^3)/x^2", "x + SQRT(x)"),
    # ODE.MTH's canonic forms read the denominator, that of the Bessel equation.
    ("(4*x^(18/7) - 3*x^2)/(4*x^4)", "(4*x^(4/7) - 3)/(4*x^2)"),
    # The base may be a sum, a call, a constant, or the magnitude of what is squared.
    ("((x + 1)^(1/3) - 1)/((x + 1)^(1/6) - 1)", "(x + 1)^(1/6) + 1"),
    ("(x + 1 + SQRT(x + 1))/SQRT(x + 1)", "SQRT(x + 1) + 1"),
    ("(ATAN(x) - 1)/(SQRT(ATAN(x)) - 1)", "SQRT(ATAN(x)) + 1"),
    ("(SQRT(pi)*x + pi)/SQRT(pi)", "x + SQRT(pi)"),
    ("x^2/ABS(x)^(3/2)", "SQRT(ABS(x))"),
    # What does not cancel stays, as `x/(x + 1)` and `(x - 1)/(x + 1)` do.
    ("SQRT(x)/(SQRT(x) + 1)", "SQRT(x)/(SQRT(x) + 1)"),
    ("(SQRT(x) - 1)/(SQRT(x) + 1)", "(SQRT(x) - 1)/(SQRT(x) + 1)"),
    ("1 - 1/(SQRT(x) + 1)", "1 - 1/(SQRT(x) + 1)"),
    # A product stays one, as `x*(1 - x^2)` does.
    ("x^(1/3)*(1 - x^(2/3))", "x^(1/3)*(1 - x^(2/3))"),
    # The cube of the root is r*y. One r cancels on the input domain.
    ("(r^2 - (r*y)^(4/3))*(r*y)^(2/3)/r^2", "(r - y*(r*y)^(1/3))*(r*y)^(2/3)/r"),
    ("SQRT(x)*(y + 1)", "SQRT(x)*(y + 1)"),
    # DUG newsletter 60, ROSETTE.DFW: the deltoid's `x = t*(r^2 - t^2)/r^2` at
    # `t = (y^2*r^2/x)^(1/3)`. Derive 6 gives `SIGN(x^(2/3))*ABS(r*y)^(2/3)/x^(1/3) -
    # y^2/x`.
    (
        "SUBST(t*(r^2 - t^2)/r^2, t, (y^2*r^2/x)^(1/3))",
        "(ABS(r)^(2/3) - (1/x)^(2/3)*ABS(y)^(4/3))*(1/x)^(1/3)*ABS(y)^(2/3)",
    ),
    # A sum goes over one denominator and is divided out, as `1/x + 1/x^2` and
    # `x^2/(x + 1) + y` are.
    ("1/SQRT(x) + 1/x", "(SQRT(x) + 1)/x"),
    ("1/(SQRT(x) + 1) + 1/(SQRT(x) - 1)", "2*SQRT(x)/(x - 1)"),
    ("x/(SQRT(x) + 1) + y", "SQRT(x) + y + 1/(SQRT(x) + 1) - 1"),
    # Under another root too, and only up to a degree that can be read.
    ("SQRT((x + y)/SQRT(x))", "SQRT((x + y)/SQRT(x))"),
    ("SQRT((x + 1)/x^(1/3))", "SQRT((x + 1)/x^(1/3))"),
    ("x^400/(x^(1/12) + 1) + y", "y + x^400/(x^(1/12) + 1)"),
    (
        "1/(SQRT(x) + 1) + 1/(x^(1/3) + 1) + 1/(x^(1/5) + 1)",
        "1/(SQRT(x) + 1) + 1/(x^(1/3) + 1) + 1/(x^(1/5) + 1)",
    ),
]


@pytest.mark.parametrize(("text", "expected"), OVER_ROOTS, ids=str)
def test_roots_of_one_base_are_written_as_powers_of_one_variable(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(("text", "expected"), OVER_ROOTS, ids=str)
def test_a_quotient_over_roots_keeps_its_value(text, expected):
    """Wherever the quotient is defined, its answer is, with the same value."""
    samples = [sp.Rational(p, q) for p, q in ((-7, 5), (0, 1), (1, 3), (1, 1), (5, 2))]
    given, answer = (to_sympy(parse(t), Context()).doit() for t in (text, expected))
    symbols = sorted(given.free_symbols | answer.free_symbols, key=str)
    for values in itertools.product(samples, repeat=len(symbols)):
        point = dict(zip(symbols, values))
        value = given.subs(point)
        if value.has(sp.zoo, sp.nan, sp.oo):
            continue
        assert abs(complex((value - answer.subs(point)).evalf(30))) < 1e-20, point


def test_a_sum_is_divided_out_where_the_leading_coefficient_is_a_number():
    """`1/a - 1/(a*(a*x + 1)) + y` would be undefined for `a = 0`. A factor common to the
    denominator's coefficients is no part of the leading one."""
    divided = "y + 1/a - 1/(a*(x + 1))"
    assert simp("x/(a*x + a) + y") == divided
    assert simp(divided) == divided
    assert simp("SQRT(x)/(a*SQRT(x) + a) + y") == "y + 1/a - 1/(a*(SQRT(x) + 1))"
    assert simp("x/(a*x + 1) + y") == "y + x/(a*x + 1)"
    assert simp("SQRT(x)/(a*SQRT(x) + 1) + y") == "y + SQRT(x)/(a*SQRT(x) + 1)"
    assert simp("1/(a*x + 1) + a*x/(a*x + 1) + x*z") == "x*z + 1"


#: A factor of a quotient crosses the line as its conjugate where that leaves nothing new
#: behind, two conjugates on one side are multiplied, and any other quotient stays.
CONJUGATES = [
    # Below the line: the norm is a number.
    ("1/(SQRT(q^2 + 1) - q)", "SQRT(q^2 + 1) + q"),
    ("a/(SQRT(q^2 + 4) - q)", "a*(SQRT(q^2 + 4) + q)/4"),
    ("y/(SQRT(x + 1) + SQRT(x))", "y*(SQRT(x + 1) - SQRT(x))"),
    ("1/(SQRT(q^2 + 1) - q)^2", "(SQRT(q^2 + 1) + q)^2"),
    ("#i/(SQRT(q^2 + 4) - q)", "#i*(SQRT(q^2 + 4) + q)/4"),
    ("t^2 - 4/(SQRT(a^2 + 1) + a)", "-4*SQRT(a^2 + 1) + 4*a + t^2"),
    # The norm is cancelled by what stands above. The same generator
    # occurs outside and under a root, even when it contains a product.
    (
        "SIN((a+1)*(t+1))/(SQRT(x+SIN((a+1)*(t+1)))+SQRT(x))",
        "SQRT(SIN((a + 1)*(t + 1)) + x) - SQRT(x)",
    ),
    ("2^y/(SQRT(x+2^y)+SQRT(x))", "SQRT(2^y + x) - SQRT(x)"),
    ("(x^3-y^2)/(x^(3/2)+y)", "x^(3/2) - y"),
    # The norm uses ABS(x+1)^2 = (x+1)^2 before collecting.
    (
        "1/(ABS(x+1)+1+SQRT(x^2+2*x+3+2*ABS(x+1)))",
        "-ABS(x + 1) + SQRT(2*ABS(x + 1) + x^2 + 2*x + 3) - 1",
    ),
    ("(q^2 + 1)/(SQRT(q^2 + 2) - 1)", "SQRT(q^2 + 2) + 1"),
    ("(x + 1)/(SQRT(x + 2) + 1)", "SQRT(x + 2) - 1"),
    ("(x^2 - 1)/(x - SQRT(2*x^2 - 1))", "-SQRT(2*x^2 - 1) - x"),
    ("(q^2 + 1)^2/(SQRT(q^2 + 2) - 1)^3", "(SQRT(q^2 + 2) + 1)^2/(SQRT(q^2 + 2) - 1)"),
    # Above the line: the norm is cancelled by what stands below.
    ("(SQRT(q^2 + 2) + 1)/(q^2 + 1)", "1/(SQRT(q^2 + 2) - 1)"),
    ("(y + y*SQRT(x + 1))/x", "y/(SQRT(x + 1) - 1)"),
    ("(1 - SQRT(1 - a))/a", "1/(SQRT(1 - a) + 1)"),
    # A sum that the denominator divides. A solution of a trigonometric system in
    # Reuleaux.dfw (Derive User Group Newsletter 108); its two roots have one radicand up
    # to a factor 3.
    (
        "-(a*SQRT(-3*x^2 + 6*a*x + 9*a^2) + x*SQRT(-x^2 + 2*a*x + 3*a^2) + a*SQRT(-x^2"
        " + 2*a*x + 3*a^2) - SQRT(3)*x^2 - (1 - 4*SQRT(3))*a*x - (SQRT(3) - 5)*a^2)"
        "/(SQRT(3)*SQRT(-x^2 + 2*a*x + 3*a^2) - x + 5*a)",
        "-SQRT(-x^2 + 2*a*x + 3*a^2)/2 - SQRT(3)*x/2 + (SQRT(3) - 2)*a/2",
    ),
    # Conjugates on one side, as often as both occur, and a cube root's cofactor.
    ("(SQRT(a^2 + 1) + a)*(SQRT(a^2 + 1) - a)", "1"),
    ("(SQRT(q^2 + 1) + q)^2*(SQRT(q^2 + 1) - q)", "SQRT(q^2 + 1) + q"),
    ("x*(SQRT(x + 1) - SQRT(x))*(SQRT(x + 1) + SQRT(x))", "x"),
    ("(SQRT(x^2 + y^2) - x)*(SQRT(x^2 + y^2) + x)", "y^2"),
    ("(x + SQRT(2))*(x - SQRT(2))", "x^2 - 2"),
    ("(x^(1/3) - 1)*(x^(2/3) + x^(1/3) + 1)", "x - 1"),
    # What fits neither case stays, and so do sums without a root in common.
    ("1/(SQRT(q^2 + 2) - 1)", "1/(SQRT(q^2 + 2) - 1)"),
    ("1/(SQRT(q^2 + 1) + q^2 + 2)", "1/(SQRT(q^2 + 1) + q^2 + 2)"),
    (
        "(SQRT(q^2 + 2) + 1)/(SQRT(q^2 + 2) - 1)",
        "(SQRT(q^2 + 2) + 1)/(SQRT(q^2 + 2) - 1)",
    ),
    (
        "(SQRT(u) - SQRT(v))/(SQRT(u) + SQRT(v)) + x*SQRT(w)",
        "SQRT(w)*x + (SQRT(u) - SQRT(v))/(SQRT(u) + SQRT(v))",
    ),
    ("(x - 1)/(SQRT(1 - x) - x + 1)", "-SQRT(1 - x)/(SQRT(1 - x) + 1)"),
    (
        "(x + 1)^(-1/2)/(-(x + 1)) + 1/(2*SQRT(x + 1) + SQRT(2))",
        "1/(2*SQRT(x + 1) + SQRT(2)) - 1/(x + 1)^(3/2)",
    ),
    (
        "(SQRT(y) + 1)*(SQRT(y) + 2)/((y^(3/2) + SQRT(y))*(y^2 + y))",
        "(SQRT(y) + 1)*(SQRT(y) + 2)/(y^(3/2)*(y + 1)^2)",
    ),
    ("1/(SQRT(x) + 1)", "1/(SQRT(x) + 1)"),
    ("(1 - x)/(SQRT(x + 2) + 1)", "(1 - x)/(SQRT(x + 2) + 1)"),
    ("(SQRT(x) + 1)*(SQRT(x) + 2)", "(SQRT(x) + 1)*(SQRT(x) + 2)"),
    ("(x - 1)*(x + 1)", "(x + 1)*(x - 1)"),
]

#: A quotient is put over one line where a sum below has a denominator, or a factor beside
#: a sum above cancels one in it. A reciprocal exponential is such a denominator; `x^(-n)`
#: is none, as `x^n` may be undefined where it is 0.
OVER_ONE_LINE = [
    ("2^(-b*t)/(a-b)-2^(-a*t)/(a-b)", "(2^(-b*t) - 2^(-a*t))/(a - b)"),
    ("#e^(-b*t)/(a-b)-#e^(-a*t)/(a-b)", "(#e^(-b*t) - #e^(-a*t))/(a - b)"),
    ("1/(1 + 1/x)", "x/(x + 1)"),
    ("(1/x + 1)/(1/y + 1)", "y*(x + 1)/(x*(y + 1))"),
    ("1/(1 + 1/x)^2", "x^2/(x + 1)^2"),
    ("1/(1 + 1/SQRT(x + 1))", "SQRT(x + 1)/(SQRT(x + 1) + 1)"),
    ("1/(SQRT(x + 1) + 1/x)", "x/(x*SQRT(x + 1) + 1)"),
    ("x*(1/x + 1/y)", "(x + y)/y"),
    ("(1 - 2*y^2/(x^2 + y^2))*(x^2 + y^2)", "x^2 - y^2"),
    ("(1/x + 1)/(y + 1)", "(1/x + 1)/(y + 1)"),
    ("1/(#e^(-x) + 1)", "#e^x/(#e^x + 1)"),
    ("(#e^x - #e^(-x))/(#e^x + #e^(-x))", "(#e^(2*x) - 1)/(#e^(2*x) + 1)"),
    ("1/(#e^(x + 1) + #e^(-x - 1))", "#e^(x + 1)/(#e^(2*x + 2) + 1)"),
    ("1/(#e^(1 - x) + 1)", "#e^x/(#e^x + #e)"),
    ("1/(1 - #e^(x - 1))", "1/(1 - #e^(x - 1))"),
    (
        "1/((1 - #e^(-2*x))/(2*x - 2) + x)",
        "2*#e^(2*x)*(x - 1)/(#e^(2*x)*(2*x^2 - 2*x + 1) - 1)",
    ),
    ("1/(x^(-n) + 1)", "1/(x^(-n) + 1)"),
    # Above the line it is a factor, which only what cancels it takes for a denominator,
    # and exponentials of two bases are not multiplied into each other.
    ("(#e^(-y) + 1 + 1/x)/(1 + 1/x)", "(x*(#e^(-y) + 1) + 1)/(x + 1)"),
    ("1/(#e^(-2*x) - 2^x)", "1/(#e^(-2*x) - 2^x)"),
    # A power of a sum is a product of sums.
    ("(1/(1 + 1/x) + 1)^2", "(2*x + 1)^2/(x + 1)^2"),
    ("(x/2 - 1/2)^2", "(x - 1)^2/4"),
    ("(x/2 + 1/3)^1000", "(x/2 + 1/3)^1000"),
    ("(x/2 - 1/2)*(y + 1)", "(x - 1)*(y + 1)/2"),
    # A sum goes over a denominator its terms share, but for the terms over another.
    ("x/a + y/a + z/b", "(x + y)/a + z/b"),
    ("x/TAN(x) + LN(y)/a + LN(z)/a", "x*COT(x) + (LN(y) + LN(z))/a"),
]

#: Exponentials of one exponent meet in a product, as Derive writes `SINH(x)*COSH(x)`, and
#: in a sum; a power of a sum stays one.
EXPONENTIALS_MULTIPLIED = [
    ("SINH(x)*COSH(x)", "#e^(2*x)/4 - #e^(-2*x)/4"),
    ("y*(#e^x - #e^(-x))*(#e^x + #e^(-x))", "y*(#e^(2*x) - #e^(-2*x))"),
    ("#e^(-x)*(#e^x + 1)/a", "(#e^(-x) + 1)/a"),
    ("#e^(-x - 1)*(y*#e^(x + 1) + z)", "z*#e^(-x - 1) + y"),
    ("x*(#e^(a*x) - #e^(-a*x))^2 - x*(#e^(a*x) + #e^(-a*x))^2", "-4*x"),
    ("TANH(x + y) - (TANH(x) + TANH(y))/(1 + TANH(x)*TANH(y))", "0"),
    ("(#e^x + 1)*(#e^(-y) + 1)", "(#e^x + 1)*(#e^(-y) + 1)"),
    ("(#e^x - #e^(-x))^2", "(#e^x - #e^(-x))^2"),
    # A factor common to the terms of a sum is taken out beside an exponential.
    ("alpha - #e^(-p*t)*(p*t*alpha + alpha)", "alpha*(1 - #e^(-p*t)*(p*t + 1))"),
    ("#e^z*(4*x^4 - 6*x^2)", "2*x^2*#e^z*(2*x^2 - 3)"),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    CONJUGATES + OVER_ONE_LINE + EXPONENTIALS_MULTIPLIED,
    ids=str,
)
def test_a_quotient_is_written_over_one_line_without_loss(text, expected):
    """The answer, that it is a fixed point, and its value, with no point lost: the
    samples include those where a norm or a denominator vanishes."""
    assert simp(text) == expected
    assert simp(expected) == expected
    samples = [sp.Rational(p, q) for p, q in ((-7, 5), (-1, 1), (0, 1), (1, 1), (5, 2))]
    given, answer = (to_sympy(parse(t), Context()).doit() for t in (text, expected))
    symbols = sorted(given.free_symbols | answer.free_symbols, key=str)
    if len(symbols) > 2:
        samples = samples[1:4]
    for values in itertools.product(samples, repeat=len(symbols)):
        point = dict(zip(symbols, values))
        value = given.subs(point)
        if value.has(sp.zoo, sp.nan, sp.oo):
            continue
        assert abs(complex((value - answer.subs(point)).evalf(30))) < 1e-20, point


#: Exponential Expand keeps `#e^(x + y)` apart as `#e^x*#e^y`, also where a denominator is
#: cleared of it, and the other directions keep it together. A base declared positive is
#: one as `#e` is.
EXPONENTIALS_BY_DIRECTION = [
    ("1/(#e^(-x - y) + 1)", "#e^x*#e^y/(#e^x*#e^y + 1)", Direction.EXPAND),
    ("TANH(x + y)", "(#e^(2*x)*#e^(2*y) - 1)/(#e^(2*x)*#e^(2*y) + 1)", Direction.EXPAND),
    ("#e^(x - y)*(#e^y + 1)", "#e^x*(#e^(-y) + 1)", Direction.EXPAND),
    # The terms of an exponent are the same whether it is typed multiplied out or not.
    (
        "TANH(x*(y + 1))",
        "(#e^(2*x)*#e^(2*x*y) - 1)/(#e^(2*x)*#e^(2*x*y) + 1)",
        Direction.EXPAND,
    ),
    ("1/(#e^(-x*(y + 1)) + 1)", "#e^x*#e^(x*y)/(#e^x*#e^(x*y) + 1)", Direction.EXPAND),
    (
        "SECH((x + y)^2)",
        "2*#e^(x^2)*#e^(2*x*y)*#e^(y^2)/(#e^(2*x^2)*#e^(4*x*y)*#e^(2*y^2) + 1)",
        Direction.EXPAND,
    ),
    ("1/(#e^(-x - y) + 1)", "#e^(x + y)/(#e^(x + y) + 1)", Direction.COLLECT),
    (
        "(#e^(x + y) + 1)*(#e^(-x - y) + 1)",
        "#e^(-x - y) + #e^(x + y) + 2",
        Direction.COLLECT,
    ),
    ("(a^x - a^(-x))/(a^x + a^(-x))", "(a^(2*x) - 1)/(a^(2*x) + 1)", Direction.AUTO),
]


@pytest.mark.parametrize(
    ("text", "expected", "direction"), EXPONENTIALS_BY_DIRECTION, ids=str
)
def test_exponentials_are_written_as_their_direction_says(text, expected, direction):
    context = declared("a :epsilon Real (0, inf)", exponential=direction)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_the_terms_of_a_long_exponent_are_told_apart():
    """A sum gives its own terms however many there are, and what is built of them is read
    back as the same, so that a denominator cleared of them cancels."""
    names = "abcdfghjklmno"
    total = " + ".join(names)
    apart = "*".join(f"#e^{name}" for name in names)
    expand = Context(exponential=Direction.EXPAND)
    for context, power in ((Context(), f"#e^({total})"), (expand, apart)):
        assert simp(f"1/(#e^(-({total})) + 1)", context) == f"{power}/({power} + 1)"
        assert simp(f"#e^({total})*(#e^(-({total})) + 1)", context) == f"{power} + 1"
    squares = " + ".join(f"#e^(-({u} + {v})^2)" for u, v in ("ab", "cd", "fg", "hj", "kl"))
    cleared = simp(f"1/({squares})", expand)
    assert "#e^(-" not in cleared
    assert simp(cleared, expand) == cleared


def test_a_quotient_cancels_over_the_numeric_roots_in_it():
    # `x + SQRT(2)` divides both, which only the field of `SQRT(2)` shows.
    text = "(x^3 + (SQRT(2) - 2)*x^2 - (2*SQRT(2) + 3)*x - 3*SQRT(2))/(x^2 - 2)"
    assert simp(text) == "(x^2 - 2*x - 3)/(x - SQRT(2))"
    assert simp(f"FACTOR({text})") == "(x + 1)*(x - 3)/(x - SQRT(2))"
    # Roots of too high an order for that don't keep the rest from cancelling.
    text = "(x + 2^(1/11))*(x^2 - 1)/((x + 3^(1/13))*(x - 1))"
    assert simp(text) == "(x + 1)*(x + 2^(1/11))/(x + 3^(1/13))"


def test_a_root_of_a_power_is_not_the_power_of_the_root():
    """For a negative `v`, `SQRT(v^3)`, which is `SQRT(v)*ABS(v)`, and `v^(3/2)` are
    conjugates, so neither the quotient nor the quotient of the two sums cancels."""
    assert simp("(SQRT(v^3) + 1)/(v^(3/2) + 1)") == "(SQRT(v)*ABS(v) + 1)/(v^(3/2) + 1)"
    numerator = "y - x*(SQRT(v^3)/(1 - v) + v/(v - 1))"
    denominator = "y + v*x/(SQRT(v) + 1)"
    assert simp(f"({numerator})/({denominator})") == (
        "(x*(v - SQRT(v)*ABS(v)) + y*(1 - v))/((1 - SQRT(v))*(v*x + y*(SQRT(v) + 1)))"
    )
    positive = declared("v :epsilon Real (0, inf)")
    assert simp(f"({numerator})/({denominator})", positive) == "1"


def test_square_reduction_agrees_with_polynomial_remainders():
    x, y, t, u = sp.symbols("x y t u")
    rules = [(t, (u + x)**2), (u, 1 - y**2)]
    for n in range(9):
        polynomial = (t**n + u**n) * (t + x) + 1
        expected = polynomial
        for symbol, square in rules:
            expected = sp.rem(expected, symbol**2 - square, symbol)
        assert squares_reduced(polynomial.expand(), rules) == expected.expand()
    # Decline before expanding or building an enormous integer.
    assert squares_reduced(t**(10**10), rules) is None
    assert squares_reduced(t**(10**10), [(t, sp.Integer(2))]) is None


def test_conjugation_is_a_polynomial_identity():
    """Check the norm independently by multiplication, including at a
    vanishing root. A call in a coefficient keeps its argument."""
    x, y = sp.symbols("x y", real=True)
    call = sp.sin((x + 1) * (y + 1))
    root = sp.sqrt(x)
    for total in (root + call, x * (root + y) + 1, root + sp.sqrt(y), root**3 + y):
        pairs = conjugates(total)
        assert pairs
        for other, norm in pairs:
            assert sp.expand(total * other - norm) == 0
            assert (total * other - norm).subs(x, 0).expand() == 0
    assert conjugates(root + call) == [(root - call, x - call**2)]
    # No real assumption on z. The norm must keep the modulus.
    bars = sp.Abs(sp.Symbol("z"))
    assert conjugates(root + bars) == [(root - bars, x - bars**2)]
    # Flipping a root inside a reciprocal could introduce a pole at x=1.
    assert not conjugates(1 / (root + 1) + root / (root + 1))


def test_conjugates_in_a_logarithm_are_multiplied():
    assert simp("LN((SQRT(a) + 1)*(SQRT(a) - 1))") == "LN(a - 1)"


#: Terms over one root, with other factors below, go over a common denominator where
#: the radicand then divides the numerator and the sum shortens.
SHARED_ROOTS = [
    # DUG newsletter 60, ROSETTE2.DFW: a solution of `ladder = perp1`, which Derive 6
    # gives as `t*SQRT(r^2 - t^2)/r^2`.
    ("t/SQRT(r^2 - t^2) - t^3/(r^2*SQRT(r^2 - t^2))", "t*SQRT(r^2 - t^2)/r^2"),
    ("x/(a*SQRT(x - 1)) - 1/(a*SQRT(x - 1))", "SQRT(x - 1)/a"),
    # Over one denominator the radicand doesn't divide out, and the sum is no shorter.
    ("t/SQRT(u) - t^3/(r^2*SQRT(u))", "t/SQRT(u) - t^3/(r^2*SQRT(u))"),
]


@pytest.mark.parametrize(("text", "expected"), SHARED_ROOTS, ids=str)
def test_terms_over_one_root_combine_where_the_radicand_divides_out(text, expected):
    assert simp(text) == expected


#: Exponentials of fractional multiples of one exponent are powers of one exponential,
#: and the quotient cancels in it; so does a power of a perfect-power base.
OVER_EXPONENTIALS = [
    ("(#e^x - 1)/(#e^(x/2) + 1)", "#e^(x/2) - 1"),
    ("(#e^(-x) - 1)/(#e^(-x/2) + 1)", "#e^(-x/2) - 1"),
    ("(4^x - 1)/(2^x + 1)", "2^x - 1"),
]


@pytest.mark.parametrize(("text", "expected"), OVER_EXPONENTIALS, ids=str)
def test_a_quotient_in_exponentials_of_one_exponent_cancels(text, expected):
    assert simp(text) == expected


#: Cancel in the exponential basis before writing the remaining phases.
OVER_SINES = [
    ("EXP(#i*x)", "COS(x) + #i*SIN(x)"),
    ("(#e^(#i*x) - #e^(-#i*x))/(2*#i)", "SIN(x)"),
    ("(a - #i*b)*#e^(#i*x)/2 + (a + #i*b)*#e^(-#i*x)/2", "a*COS(x) + b*SIN(x)"),
    ("#e^((-1 + #i)*x)/2 + #e^((-1 - #i)*x)/2", "#e^(-x)*COS(x)"),
    ("(#e^(2*#i*x) - 1)/(#e^(2*#i*x) + 1)", "#i*TAN(x)"),
    (
        "(a*#e^(#i*y) - b)*#e^(-#i*x*y)/(#e^(#i*y) - #e^(-#i*y))"
        " + (a - b*#e^(#i*y))*#e^(#i*x*y)/(1 - #e^(2*#i*y))",
        "(b*SIN(x*y) - a*SIN(y*(x - 1)))/SIN(y)",
    ),
    ("a*#e^(#i*x) + b*#e^(-#i*x)", "(a + b)*COS(x) + #i*(a - b)*SIN(x)"),
    ("#e^(x + #i*y)", "#e^x*(COS(y) + #i*SIN(y))"),
]


@pytest.mark.parametrize(("text", "expected"), OVER_SINES, ids=str)
def test_imaginary_exponentials_of_real_angles_are_cosines_and_sines(text, expected):
    assert simp(text) == expected


def test_a_symbolic_power_common_to_numerator_terms_cancels():
    # ODE.MTH's CANONIC_3 for the Bessel equation in `(x - r)^(2*k + 2)*y''`.
    context = declared("k :epsilon Real (0, inf)")
    text = "x^2*x^(-4*k - 4)*(x^(2*k + 2)*(z^2 - v^2*x^(2*k)) + x^(4*k + 2)/4)"
    assert simp(text, context) == "x^(-2*k)*z^2 - v^2 + 1/4"


def test_an_exponential_common_to_the_terms_is_taken_out_once():
    # ODE.MTH's SYMMETRIC_G_1 transforms `y*y'' - (a + 1)*y'^2` into this. The normal
    # form writes `-2*t` in the exponent as `(-1)*2*t`, which sympy does not cancel
    # against the factor's `-2*t`, so taking the factor out was repeated without end.
    a, t, y1, y2 = sp.symbols("a t y1 y2")
    power = sp.exp(-2 * t + 2 * sp.Symbol("u"))
    written = normal_form(-a * y1**2 * power - y1 * power + y2 * power)
    assert sp.expand(written - (y2 - y1 - a * y1**2) * power) == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2^(n + 1)*n - 2^(n + 1) + 2", "2^(n + 1)*(n - 1) + 2"),
        ("2^(n + 1)*n - 2^(n + 1)", "2^(n + 1)*(n - 1)"),
        ("pi^(n + 1)*n - pi^(n + 1) + 2", "pi^(n + 1)*(n - 1) + 2"),
    ],
    ids=str,
)
def test_a_power_to_a_sum_is_taken_out_of_the_terms_written_with_it(text, expected):
    # Sympy does not cancel `2^(n + 1)` against `2^(-n - 1)`.
    assert simp(text) == expected


def test_the_normal_form_does_not_depend_on_which_equal_numbers_are_shared():
    # Sympy does not intern its numbers: after its cache is cleared, `Integer(4)` is a
    # new object, equal to the old one. A product whose coefficient and the side of a
    # relation inside it are two such objects is the same expression as one where they
    # are one object, and is written the same. The relation stays as it is; deciding
    # it is up to Simplify.
    mod = sp.Function("MOD")
    four = sp.Integer(4)
    sp.core.cache.clear_cache()
    other = sp.Integer(4)
    assert four is not other
    call = mod(sp.StrictGreaterThan(0, other, evaluate=False), 0)
    shared = sp.Mul._from_args((other, call))
    apart = sp.Mul._from_args((four, call))
    assert sp.srepr(shared) == sp.srepr(apart)
    assert sp.srepr(normal_form(apart)) == sp.srepr(normal_form(shared))
    assert sp.srepr(normal_form(apart)) == sp.srepr(shared)


def test_the_size_of_a_power_of_a_sum_is_counted_exactly():
    # `(x + y + z)^n` has `C(n + 2, 2)` terms: 19,900 for 198, which is within the
    # bound, and 20,100 for 199, which is past it. An exponent with hundreds of digits
    # is counted too, past the bound, rather than overflowing.
    x, y, z = sp.symbols("x y z")
    assert expands_within_reach((x + y + z) ** 198)
    assert not expands_within_reach((x + y + z) ** 199)
    assert not expands_within_reach((x + y) ** (10**400))


def test_the_size_of_a_power_counts_what_multiplying_out_builds():
    # Multiplying out expands a denominator and the arguments of a call too.
    x, y = sp.symbols("x y")
    assert expands_within_reach(1 / (x + y) ** 3)
    assert not expands_within_reach(1 / (x + y) ** (10**400))
    assert expands_within_reach(sp.sin((x + y) ** 3))
    assert not expands_within_reach(sp.sin((x + y) ** (10**400)) + x)
    assert not expands_within_reach(sp.sqrt((x + y) ** (10**400) + 1))
    assert not expands_within_reach(x ** ((x + y) ** (10**400)))


# Each power is just past the bound on what multiplying out builds, so that a step
# that ignored it would take seconds, not run out of memory.
PAST_REACH = [
    # Over one denominator, the sum's numerator would be `(x + 1)^20001 + x`.
    ("1/(x + 1)^20001 + 1/x", "1/x + 1/(x + 1)^20001"),
    # Exponents are compared without being multiplied out.
    ("x^(-(y + 1)^20001)*(x^((y + 1)^20001) + z)", "x^(-(y + 1)^20001)*z + 1"),
]


@pytest.mark.parametrize(("text", "expected"), PAST_REACH)
def test_a_power_past_reach_is_not_multiplied_out(text, expected):
    start = time.perf_counter()
    assert simp(text) == expected
    assert time.perf_counter() - start < 5


def test_a_power_past_reach_is_not_multiplied_out_to_be_printed():
    # A power of a sum in a product is ordered by the base's degree, which a base past
    # reach does not have.
    x = sp.Symbol("x")
    assert printer._polynomial_key((x + 1) ** 20001 + 2, ("x",)) == ((0,), ())
    start = time.perf_counter()
    assert simp("((x + 1)^20001 + 1)/x + 1/x") == "((x + 1)^20001 + 2)/x"
    assert time.perf_counter() - start < 5


def test_the_rewrites_hold_a_power_past_reach_as_a_symbol():
    x, y = sp.symbols("x y", real=True)
    power = (x + 1) ** (10**400)
    held, seal = sealing.sealed(sp.sin(power) ** 2 + y, {sealing.REACH})
    (symbol,) = seal.kernels
    assert seal.kernels[symbol] == power
    assert held == sp.sin(symbol) ** 2 + y
    # What it knows of the power's value, for identities that hold only for some.
    assert symbol.is_nonnegative
    # Inside an integral the power depends on the variable bound there.
    integral = sp.Integral(power, x)
    held, seal = sealing.sealed(integral, {sealing.REACH})
    assert held == integral and not seal.kernels
    for text, expected in [
        ("SIN((x + 1)^20001)^2 + COS((x + 1)^20001)^2", "1"),
        ("SQRT((x + 1)^20001 + 1) + x", "SQRT((x + 1)^20001 + 1) + x"),
    ]:
        start = time.perf_counter()
        assert simp(text) == expected
        assert time.perf_counter() - start < 5


#: A kernel is finished once and sealed from then on (see `sealing`): the sum around it
#: sees one generator and does not multiply out its argument, which is written as it is
#: alone.
SEALED_KERNELS = [
    *(
        (f"a + {head}((a+1)*(t+1))", f"{head}((a + 1)*(t + 1)) + a")
        for head in ("#e^", "2^", "ABS", "SIGN")
    ),
    ("x+(x+ABS(x+1))^2", "2*x*ABS(x + 1) + 2*x^2 + 3*x + 1"),
    ("y+(1+ABS(x+1))^2", "2*ABS(x + 1) + x^2 + 2*x + y + 2"),
    (
        "y+(1+ABS(x+1))^4",
        "4*(x^2 + 2*x + 2)*ABS(x + 1) + x^4 + 4*x^3 + 12*x^2 + 16*x + y + 8",
    ),
    ("SQRT(SIN((a+1)*(t+1))^2+2*SIN((a+1)*(t+1))+1)", "SIN((a + 1)*(t + 1)) + 1"),
    ("a + SIN((a^2 + 1)*(t^2 - 4))", "SIN((a^2 + 1)*(t^2 - 4)) + a"),
]


@pytest.mark.parametrize(("text", "expected"), SEALED_KERNELS, ids=str)
def test_a_kernel_is_written_alike_whatever_stands_beside_it(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected
    _same_values(text, expected, Context())


@pytest.mark.parametrize("precision", [Precision.MIXED, Precision.APPROXIMATE])
def test_an_argument_is_finished_alike_in_every_precision(precision):
    """A kernel's argument is finished exactly, and only the whole answer is
    approximated: the spellings write it as under Exact."""
    context = Context().with_precision(precision)
    assert simp("LN(1/TAN(x))", context) == "LN(COT(x))"
    assert simp("SIN(SQRT(768*x + 1280))", context) == "SIN(16*SQRT(3*x + 5))"


def test_a_placeholder_knows_its_kernel_alone():
    """A sealed kernel's placeholder answers for its value as the kernel does, but
    cannot carry what the kernel is beside something else."""
    q = sp.Symbol("q", real=True)
    root = sp.sqrt(q**2 + 1)
    held, seal = sealing.sealed(root - q, sealing.KINDS)
    (placeholder,) = seal.kernels
    assert held == placeholder - q
    assert placeholder.is_positive and placeholder.is_real
    assert (root - q).is_positive and held.is_positive is None


def test_a_seal_records_a_step_whose_result_changes_as_its_kernels_go_back(
    monkeypatch,
):
    """Sympy squares `#e^x` into `#e^(2*x)` as the kernel is put back, which no step
    chose: the check names the step and the kind of kernel, which the step should
    read."""
    record = []
    monkeypatch.setattr(sealing, "CHECKED", True)
    monkeypatch.setattr(sealing, "BROKEN", record)
    x = sp.Symbol("x", real=True)
    held, seal = sealing.sealed(sp.exp(x) + 1, {sealing.EXPONENTIAL})
    assert seal.restored(held**2, "squaring") == (sp.exp(x) + 1) ** 2
    assert record == []
    squared = sp.exp(2 * x) + 2 * sp.exp(x) + 1
    assert seal.restored(sp.expand(held**2), "expanding") == squared
    assert [entry.split(":")[:2] for entry in record] == [["expanding", " exponential"]]


def test_a_lone_variable_or_a_rational_number_goes_through_no_rewrite(monkeypatch):
    def applied(self, expression):
        raise AssertionError(f"a rule was applied to {expression}")

    monkeypatch.setattr(pipeline._Builder, "region", applied)
    for value in (sp.Symbol("x", real=True), sp.Dummy("answer"), sp.Rational(-3, 2)):
        for context in (Context(), Context(logarithm=Direction.EXPAND)):
            assert pipeline._constructed(value, context) is value
    with pytest.raises(AssertionError, match="a rule was applied"):
        pipeline._constructed(sp.I, Context())


def test_a_definition_is_written_out_even_when_optional_rewrites_are_declined(monkeypatch):
    monkeypatch.setattr(pipeline, "bounded", lambda value, rewrite: value)
    x, y = sp.symbols("x y", real=True)
    for value, written in (
        (sp.Max(x, y), sp.Abs(x - y) / 2 + x / 2 + y / 2),
        (sp.sec(x), 1 / sp.cos(x)),
        (sp.I**sp.I, sp.exp(-sp.pi / 2)),
        (sp.sign(sp.sinh(x)), sp.sign(x)),
        (sp.exp(x * sp.log(y)), y**x),
    ):
        assert pipeline._constructed(value, Context()) == written


def test_numbers_over_roots_are_looked_for_before_a_walk_that_rewrites_only_them():
    """An expression without a root of a number is returned without a look at its every
    part."""
    x = sp.Symbol("x", real=True)
    rootless = sp.sin(x) / (x + 1) + sp.sqrt(x) * sp.exp(2 * x)
    assert surds.surds_written(rootless) is rootless
    nested = sp.sqrt(5 + sp.sqrt(24)) + x
    assert surds.surds_written(nested) == sp.sqrt(2) + sp.sqrt(3) + x


def test_a_power_common_to_both_sides_cancels_at_once():
    # The gcd of the bases cancels in one step, not once for each unit of the power.
    start = time.perf_counter()
    assert simp("(x^2 - 1)^20001/(x - 1)^20001") == "(x + 1)^20001"
    assert simp("(x^2 - 1)^3*(x + 2)/(x - 1)^5") == "(x + 2)*(x + 1)^3/(x - 1)^2"
    assert time.perf_counter() - start < 5


def test_a_number_too_big_to_build_inside_a_power_keeps_it_as_written():
    # Sympy raises each factor of a product to the power, and the base of a power of a
    # number to the product of the exponents.
    x = sp.Symbol("x")
    assert explodes(2 * x, sp.Integer(10**20))
    assert explodes(sp.sqrt(2), sp.Integer(10**20))
    assert not explodes(2 * x, sp.Integer(3))
    assert not explodes(x, sp.Integer(10**20))
    assert not explodes(x**2, sp.Integer(10**20))
    # Each just past the bound on the bits of a number built, so that building it
    # would take seconds, not run out of memory.
    for text, expected in [
        ("(2*x)^(2*10^7)", "(2*x)^20000000"),
        ("SQRT(2)^(4*10^7)", "SQRT(2)^40000000"),
        ("(4*x + 6)^(2*10^7)/(x + 1)", "(4*x + 6)^20000000/(x + 1)"),
        ("1/(x/2 + 1)^(2*10^7)", "1/(x/2 + 1)^20000000"),
    ]:
        start = time.perf_counter()
        assert simp(text) == expected
        assert time.perf_counter() - start < 5


# -- domains: the whole of "don't guess" --------------------------------------

DOMAINS = [
    # An undeclared variable is real, and a real square has a real root.
    ("SQRT(x^2)", "ABS(x)", None),
    ("SQRT(x^2)", "SQRT(x^2)", COMPLEX_X),
    ("SQRT(x^2)", "x", POSITIVE_X),
    ("SQRT(x^2)", "-x", declared("x :epsilon Real (-inf, 0)")),
    # Below zero, a root of a negative is `#i` times a real root, so the two agree.
    ("SQRT(1/z) + 1/SQRT(z)", "0", declared("z :epsilon Real (-inf, 0)")),
    # A real `x` could be negative, and then `LN(x^2 - x)` is not
    # `LN(x) + LN(x - 1)`. Term order is the engine's.
    ("LN(x^2 - x) - LN(x)", "LN(x^2 - x) - LN(x)", None),
    ("LN(x^2 - x) - LN(x)", "LN(x - 1)", POSITIVE_X),
    ("LN(x^2)", "2*LN(ABS(x))", None),
    ("LN(x^2)", "2*LN(x)", POSITIVE_X),
    ("LN(x^3)", "LN(x^3)", None),
    ("LN(x^3)", "3*LN(x)", POSITIVE_X),
    ("SQRT(x)*SQRT(y)", "SQRT(x)*SQRT(y)", None),
    ("(-1)^(2*n)", "1", declared("n :epsilon Integer")),
    ("(-1)^(2*n)", "(-1)^(2*n)", None),
    # `pi` alone would be wrong where `m` is 0.
    (
        "INT(SIN(m*x)^2, x, 0, 2*pi)",
        "IF(m /= 0, pi, 0)",
        declared("m :epsilon Integer"),
    ),
    # 0 would be wrong where `m` is 2 or -2 (the integral is then `pi/2` or
    # `-pi/2`).
    (
        "INT(SIN(m*x)*SIN(2*x), x, 0, pi)",
        "IF(m = 2, pi/2, IF(m = -2, -pi/2, 0))",
        declared("m :epsilon Integer"),
    ),
    # Opposite frequencies have opposite sines, except at zero where
    # both sines vanish and both cosines are constant.
    (
        "INT(SIN(m*x)*SIN(n*x), x, 0, pi)",
        "IF(m = 0 AND n = 0, 0, IF(m = n, pi/2, IF(m = -n, -pi/2, 0)))",
        declared("m :epsilon Integer", "n :epsilon Integer"),
    ),
    (
        "INT(COS(m*x)*COS(n*x), x, 0, pi)",
        "IF(m = 0 AND n = 0, pi, IF(m = n OR m = -n, pi/2, 0))",
        declared("m :epsilon Integer", "n :epsilon Integer"),
    ),
    # An arctangent and the arctangent of the reciprocal sum to a right angle with the
    # sign of the argument, which covers both cases and so is not a guess. For complex
    # arguments the identity doesn't hold (`SIGN` is no longer `±1`), so the pair stays.
    ("ATAN(1/t) + ATAN(t)", "pi*SIGN(t)/2", None),
    ("ATAN(1/x) + ATAN(x)", "ATAN(1/x) + ATAN(x)", COMPLEX_X),
    # `ACOT(z)` is `pi/2 - ATAN(z)` by definition for every `z`.
    ("ACOT(x) + ATAN(x)", "pi/2", COMPLEX_X),
]

#: What a declared interval tells beyond its sign. A sympy symbol can only carry
#: assumptions like "positive", so these are questions only the bounds can answer.
INTERVALS = [
    ("ABS(x - 1)", "1 - x", "x :epsilon Real (0, 1)"),
    ("ABS(x - 1)", "1 - x", "x :epsilon Real [0, 1]"),
    ("ABS(x - 1)", "ABS(x - 1)", "x :epsilon Real (0, 2)"),
    ("ABS(x - 1)", "ABS(x - 1)", "x :epsilon Real (0, inf)"),
    ("SQRT((x - 1)^2)", "1 - x", "x :epsilon Real (0, 1)"),
    # Both bars come off, and then the sum cancels.
    ("ABS(x) + ABS(x - 1)", "1", "x :epsilon Real (0, 1)"),
    # `SIGN` needs a strict bound, since it has a third value at zero; an absolute
    # value is the same either way.
    ("SIGN(x - 1)", "-1", "x :epsilon Real (0, 1)"),
    ("SIGN(x - 1)", "SIGN(x - 1)", "x :epsilon Real (0, 1]"),
    ("ABS(x - 1)", "1 - x", "x :epsilon Real (0, 1]"),
    ("MAX(x, 1)", "1", "x :epsilon Real (0, 1)"),
    ("MIN(x, 1)", "x", "x :epsilon Real (0, 1)"),
    # Bounds are checked before `MAX` is rewritten in closed form, so a
    # bound that decides the larger argument returns it. Otherwise the formula is
    # left, its absolute value undecidable for the same reason.
    ("MAX(x, 1)", "ABS(x - 1)/2 + x/2 + 1/2", "x :epsilon Real (0, 2)"),
    # An integer variable is queried through a real stand-in, since sympy can't
    # reason about an integer bounded by a relation.
    ("ABS(n - 7)", "7 - n", "n :epsilon Integer [2, 5]"),
    ("ABS(n - 7)", "ABS(n - 7)", "n :epsilon Integer [2, 9]"),
    # A sine or cosine over an interval of angles takes the values at the ends and at
    # the turning points between: the 3.14 manual's spherical `GEOMETRY_MATRIX` has
    # `r*SIN(phi)` for `phi` in `(0, pi)`.
    ("ABS(SIN(p))", "SIN(p)", "p :epsilon Real (0, pi)"),
    ("ABS(SIN(p))", "SIN(p)", "p :epsilon Real [0, pi]"),
    ("SIGN(SIN(p))", "1", "p :epsilon Real (0, pi)"),
    ("ABS(SIN(p))", "-SIN(p)", "p :epsilon Real (pi, 2*pi)"),
    ("ABS(SIN(p))", "ABS(SIN(p))", "p :epsilon Real (0, 2*pi)"),
    ("ABS(COS(p))", "COS(p)", "p :epsilon Real (-pi/2, pi/2)"),
    ("ABS(COS(p))", "ABS(COS(p))", "p :epsilon Real (0, pi)"),
    ("ABS(SIN(p) - 1)", "1 - SIN(p)", "p :epsilon Real (0, pi)"),
    # An `IF` test and a bare relation are decided the same way.
    ("IF(x < 1, a, b)", "a", "x :epsilon Real (0, 1)"),
    ("IF(x > 1, a, b)", "b", "x :epsilon Real (0, 1)"),
    ("IF(x <= 1, a, b)", "a", "x :epsilon Real (0, 1]"),
    ("IF(x = 1, a, b)", "b", "x :epsilon Real (0, 1)"),
    ("IF(x /= 1, a, b)", "a", "x :epsilon Real (0, 1)"),
    ("IF(x < 1, a, b)", "IF(x < 1, a, b)", "x :epsilon Real (0, 2)"),
    ("x < 1", "true", "x :epsilon Real (0, 1)"),
    ("x < 1", "x < 1", "x :epsilon Real (0, 2)"),
    # Interval arithmetic bounds powers, absolute values and monotone functions of a
    # bounded quantity.
    ("ABS(x^2 - 1)", "1 - x^2", "x :epsilon Real (0, 1)"),
    ("ABS(x) < 1", "true", "x :epsilon Real (-1, 1)"),
    # Undecided, it is solved for the variable.
    ("ABS(x) < 1", "-1 < x < 1", "x :epsilon Real [-1, 1)"),
    ("ABS(x) <= 1", "true", "x :epsilon Real [-1, 1]"),
    ("LN(x) < 0", "true", "x :epsilon Real (0, 1)"),
    ("LN(x) < 0", "x < 1", "x :epsilon Real (0, 1]"),
    ("LN(x) <= 0", "true", "x :epsilon Real (0, 1]"),
    ("SQRT(x) < 1", "true", "x :epsilon Real (0, 1)"),
    ("#e^x < 3", "true", "x :epsilon Real (-1, 1)"),
    ("#e^x < 2", "#e^x < 2", "x :epsilon Real (-1, 1)"),
    ("1/x > 1", "true", "x :epsilon Real (0, 1)"),
    ("ATAN(x) > pi/4", "true", "x :epsilon Real (1, inf)"),
    # Interval arithmetic treats each occurrence of a variable independently, so it
    # misses bounds that depend on correlation: `x - x^2` is positive over `(0, 1)`,
    # but stays unresolved.
    ("ABS(x - x^2)", "ABS(x^2 - x)", "x :epsilon Real (0, 1)"),
    # A step function is constant between consecutive integers.
    ("FLOOR(x)", "0", "x :epsilon Real (0, 1)"),
    ("FLOOR(x)", "0", "x :epsilon Real [0, 1)"),
    ("FLOOR(x)", "FLOOR(x)", "x :epsilon Real (0, 1]"),
    ("FLOOR(x)", "FLOOR(x)", "x :epsilon Real (-1, 1)"),
    ("FLOOR(x + 3/2)", "1", "x :epsilon Real (-1/2, 1/2)"),
    ("FLOOR(-x)", "-1", "x :epsilon Real (0, 1)"),
    ("FLOOR(LN(x))", "1", "x :epsilon Real (3, 7)"),
    # An inverse function undoes its function when the angle stays within one
    # branch, shifted onto the principal branch.
    ("ASIN(SIN(x))", "x", "x :epsilon Real (-1, 1)"),
    ("ASIN(SIN(x))", "x", "x :epsilon Real [-pi/2, pi/2]"),
    ("ASIN(SIN(x))", "pi - x", "x :epsilon Real (2, 4)"),
    # Across the end of a branch, the branch is a function of the angle.
    (
        "ASIN(SIN(x))",
        "(x - pi*FLOOR(x/pi + 1/2))*(-1)^FLOOR(x/pi + 1/2)",
        "x :epsilon Real (1, 2)",
    ),
    ("ACOS(COS(x))", "x", "x :epsilon Real (0, 3)"),
    ("ACOS(COS(x))", "-x", "x :epsilon Real (-3, 0)"),
    ("ACOS(COS(x))", "2*pi - x", "x :epsilon Real (4, 6)"),
    ("ACOS(COS(x))", "ABS(x)", "x :epsilon Real (-1, 1)"),
    ("ATAN(TAN(x))", "x", "x :epsilon Real (-1, 1)"),
    ("ATAN(TAN(x))", "x - pi", "x :epsilon Real (2, 4)"),
    ("ATAN(TAN(x))", "x - pi*FLOOR(x/pi + 1/2)", "x :epsilon Real (1, 2)"),
]


@pytest.mark.parametrize(("text", "expected", "declaration"), INTERVALS, ids=str)
def test_an_interval_settles_what_a_sign_alone_cannot(text, expected, declaration):
    assert simp(text, declared(declaration)) == expected


def test_an_inverse_undoes_its_function_on_whichever_branch_a_real_angle_is():
    # The branch nearest the angle is `FLOOR(x/pi + 1/2)`, right at its ends too:
    # `ASIN(SIN(pi/2))` is `pi/2`, where `SIGN(COS(x))` in place of the power would
    # be ambiguous. A complex angle has no such branches.
    assert simp("ATAN(TAN(x))") == "x - pi*FLOOR(x/pi + 1/2)"
    assert simp("ASIN(SIN(x))") == "(x - pi*FLOOR(x/pi + 1/2))*(-1)^FLOOR(x/pi + 1/2)"
    assert simp("ACOS(COS(x))") == "ABS(x - 2*pi*FLOOR(x/(2*pi) + 1/2))"
    assert simp("ASIN(SIN(z))", declared("z :epsilon Complex")) == "ASIN(SIN(z))"


def test_an_inverse_undoes_its_function_at_a_complex_number_inside_a_branch():
    # The branch is the vertical strip over the real part's branch.
    assert simp("ATAN(TAN(11 + 30*#i))") == "-4*pi + 11 + 30*#i"
    assert simp("ASIN(SIN(2 + #i))") == "pi - 2 - #i"
    assert simp("ACOS(COS(4 - #i))") == "2*pi - 4 + #i"


def test_two_declared_intervals_are_asked_together():
    # Both bounds are used together, answering questions about the pair that
    # neither answers alone.
    box = declared("x :epsilon Real (0, 1)", "y :epsilon Real (2, 3)")
    assert simp("ABS(x - y)", box) == "y - x"
    assert simp("MAX(x, y)", box) == "y"
    assert simp("IF(x < y, a, b)", box) == "a"
    assert simp("x*y < 3", box) == "true"
    assert simp("x*y < 2", box) == "x*y < 2"


def test_nothing_is_settled_where_nothing_is_declared_or_bounded():
    # Without a declaration there is only the whole real line to go by, which
    # settles nothing about an unbounded argument.
    assert simp("ABS(x - 1)") == "ABS(x - 1)"
    assert simp("MAX(x, 1)") == "ABS(x - 1)/2 + x/2 + 1/2"
    assert simp("IF(x < 1, a, b)") == "IF(x < 1, a, b)"


BOUNDED = [
    # A sum bounded by nature keeps its sign for any real variable.
    ("ABS(1 + COS(x))", "COS(x) + 1"),
    ("ABS(COS(x) - 1)", "1 - COS(x)"),
    ("ABS(COS(x) - 2)", "2 - COS(x)"),
    ("ABS(SIN(x) + COS(x) - 2)", "-COS(x) - SIN(x) + 2"),
    ("ABS(1 + SIN(x)*COS(y))", "SIN(x)*COS(y) + 1"),
    ("ABS(ATAN(x) - 2)", "2 - ATAN(x)"),
    ("ABS(pi/2 - ATAN(x))", "pi/2 - ATAN(x)"),
    ("ABS(COSH(x) - 1)", "#e^x/2 + #e^(-x)/2 - 1"),
    ("SQRT((1 + COS(x))^2)", "COS(x) + 1"),
    ("MAX(COS(x), 2)", "2"),
    ("MIN(SIN(x), -1)", "-1"),
    ("SIGN(2 + COS(x))", "1"),
    # `SIGN` needs zero excluded, and `1 + COS(x)` reaches it.
    ("SIGN(1 + COS(x))", "SIGN(COS(x) + 1)"),
    # Not bounded on one side of zero.
    ("ABS(COS(x) + 1/2)", "ABS(COS(x) + 1/2)"),
    ("ABS(x*ATAN(x) + 1)", "ABS(x*ATAN(x) + 1)"),
    # A polynomial keeps its sign if its factors of odd multiplicity have no real
    # root. A square can be zero, so it settles `ABS` but not `SIGN`.
    ("ABS(x^2 + x + 1)", "x^2 + x + 1"),
    ("ABS(-x^2 + 2*x - 3)", "x^2 - 2*x + 3"),
    ("ABS(x^2 - 2*x + 1)", "x^2 - 2*x + 1"),
    ("ABS(x^2 - 2*x*y + y^2)", "x^2 - 2*x*y + y^2"),
    ("SIGN(x^2 + x + 1)", "1"),
    ("SIGN(x^2 - 2*x + 1)", "SIGN(x^2 - 2*x + 1)"),
    ("MAX(x^2 + 1, x)", "x^2 + 1"),
    ("ABS(x^2 + x - 1)", "ABS(x^2 + x - 1)"),
    ("ABS(x^3 + 1)", "ABS(x^3 + 1)"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED, ids=str)
def test_a_sign_kept_over_the_whole_real_line_needs_no_declaration(text, expected):
    assert simp(text) == expected


def test_a_reciprocal_root_is_real_where_defined_only_for_a_nonnegative_base():
    x, y = sp.symbols("x y", real=True)
    assert real_where_defined(1 / sp.sqrt(x**2 + y**2))
    assert not real_where_defined(1 / sp.sqrt(x))


#: A square root against the rest of a sum: `c*SQRT(A) + B` has the sign of `c` where
#: `c^2*A - B^2` is positive, and that of `B` where `B^2 - c^2*A` is. The first two are
#: the radicands of Cardano's formula for `x^3 + x = a` and the sum of their cube
#: roots. In the last but one the squares differ by `1 - 3*a^2`, of either sign; in the
#: last the variable is complex, and the comparison of squares says nothing.
OUTWEIGHED_ROOTS = [
    ("SIGN(SQRT(27*a^2 + 4) - 3*SQRT(3)*a)", "1", None),
    (
        "SIGN((SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3)"
        " + (SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3))",
        "1",
        None,
    ),
    ("SIGN(a - SQRT(a^2 + 1))", "-1", None),
    ("ABS(SQRT(a^2 + 1) - a)", "SQRT(a^2 + 1) - a", None),
    ("SIGN(SQRT(a^2 + 2) - SQRT(a^2 + 1))", "1", None),
    ("SIGN(a^2 + 2 - SQRT(a^2 + 1))", "1", None),
    ("SIGN(SQRT(a^2 + 1) - 2*a)", "SIGN(SQRT(a^2 + 1) - 2*a)", None),
    ("SIGN(SQRT(x^2 + 1) - x)", "SIGN(SQRT(x^2 + 1) - x)", COMPLEX_X),
    # Six terms, as many as a sum compared so may have.
    ("SIGN(SQRT((a + b + c + d + g)^2 + 1) - a - b - c - d - g)", "1", None),
]


@pytest.mark.parametrize(("text", "expected", "context"), OUTWEIGHED_ROOTS, ids=str)
def test_a_square_root_outweighing_the_rest_of_a_sum_decides_its_sign(
    text, expected, context
):
    assert simp(text, context) == expected


def test_a_sum_too_large_to_compare_with_its_root_is_left_undecided():
    """The comparison of squares is bounded by the terms of the sum, and by those of the
    sum and its radicands multiplied out: past them the sign is not sought, though here
    it is positive."""
    assert simp(
        "SIGN(SQRT((a + b + c + d + g + h)^2 + 1) - a - b - c - d - g - h)"
    ).startswith("SIGN(")
    a, b, c = sp.symbols("a b c", real=True)
    assert (sp.sqrt(a**2 + 1) - a).is_positive is True
    many = sum((-1) ** k * k * sp.sqrt(a**2 + k) for k in range(1, 31)) - a
    assert many.is_positive is None
    explosive = sp.sqrt((a + b + c + 1) ** 40 + 1) - a - b
    assert explosive.is_positive is None


def test_a_complex_variable_has_no_range():
    context = declared("z :epsilon Complex")
    assert simp("ABS(1 + COS(z))", context) == "ABS(COS(z) + 1)"
    assert simp("ABS(z^2 + z + 1)", context) == "ABS(z^2 + z + 1)"


@pytest.mark.parametrize(("text", "expected", "context"), DOMAINS, ids=str)
def test_a_rewrite_needs_a_domain_that_justifies_it(text, expected, context):
    assert simp(text, context) == expected


def test_a_one_point_interval_is_a_value():
    assert simp("x + 1", declared("x :epsilon Real [7, 7]")) == "8"


#: Conditional answers whose condition a declaration decides. The chosen branch is
#: returned; if it is the else branch, that is worked out.
DECIDED_BY_A_DECLARATION = [
    ("SUM(x^k, k, 0, inf)", "1/(1 - x)", "x :epsilon Real (-1, 1)"),
    ("SUM(x^k, k, 0, inf)", "1/(1 - x)", "x :epsilon Real (0, 1)"),
    ("SUM(k*x^k, k, 0, inf)", "x/(1 - x)^2", "x :epsilon Real (0, 1)"),
    ("SUM(x^k/k, k, 1, inf)", "-LN(1 - x)", "x :epsilon Real (-1, 1)"),
    # Past one the series takes the else branch and diverges: to `inf` for
    # positive terms and `-inf` for negative.
    ("SUM(x^k, k, 0, inf)", "inf", "x :epsilon Real (1, inf)"),
    ("SUM(x^k, k, 0, inf)", "inf", "x :epsilon Real [2, inf)"),
    ("SUM(k*x^k, k, 0, inf)", "inf", "x :epsilon Real (1, inf)"),
    ("SUM(-x^k, k, 0, inf)", "-inf", "x :epsilon Real (1, inf)"),
    # With alternating signs the sum has no limit to report, and stands as asked.
    ("SUM((-x)^k, k, 0, inf)", "SUM((-x)^k, k, 0, inf)", "x :epsilon Real (1, inf)"),
    # A declaration that doesn't decide the condition leaves it.
    (
        "SUM(x^k, k, 0, inf)",
        "IF(x < 1, 1/(1 - x), SUM(x^k, k, 0, inf))",
        "x :epsilon Real (0, 2)",
    ),
    # A power of a declared base tending to zero or infinity.
    ("LIM(x^t, t, inf)", "0", "x :epsilon Real (0, 1)"),
    ("LIM(x^t, t, inf)", "inf", "x :epsilon Real (1, inf)"),
    ("LIM(x^t, t, -inf)", "0", "x :epsilon Real (1, inf)"),
    ("LIM(x^t, t, -inf)", "inf", "x :epsilon Real (0, 1)"),
    # A user-written test is decided the same way.
    ("IF(ABS(x) < 1, a, b)", "a", "x :epsilon Real (-1, 1)"),
    ("IF(LN(x) < 0, a, b)", "a", "x :epsilon Real (0, 1)"),
    ("IF(x > 1 OR x < -1, a, b)", "b", "x :epsilon Real (-1, 1)"),
    ("IF(x < 1 AND x > 0, a, b)", "a", "x :epsilon Real (0, 1)"),
]


@pytest.mark.parametrize(
    ("text", "expected", "declaration"), DECIDED_BY_A_DECLARATION, ids=str
)
def test_a_declaration_decides_the_conditional_an_answer_comes_with(
    text, expected, declaration
):
    assert simp(text, declared(declaration)) == expected


def test_a_conditional_on_a_condition_already_asked_asks_it_once():
    # The else branch for `y*x^k` is the sum of `x^k`, whose own conditional has
    # the same condition; it fails wherever the first does, so it isn't repeated, and
    # the sum as asked stands there.
    assert simp("SUM(y*x^k, k, 0, inf)") == (
        "IF(ABS(x) < 1, y/(1 - x), SUM(x^k*y, k, 0, inf))"
    )


def test_a_recursion_guarded_by_a_declared_variable_stands():
    """A recursion whose test the declaration leaves open is not unfolded."""
    body = parse("IF(n = 0, 1, n*F(n - 1))", declaring("F"))
    functions = {"F": Definition(("n",), body)}
    assert simp("F(5)", Context(functions=functions)) == "120"
    context = replace(declared("m :epsilon Integer [0, 3]"), functions=functions)
    assert simp("F(m)", context) == "IF(m = 0, 1, m*F(m - 1))"
    # Above two, the first tests are false, so the recursion unfolds up to the
    # first undecided one.
    context = replace(declared("m :epsilon Integer (2, inf)"), functions=functions)
    assert simp("F(m)", context) == "m*(m - 1)*(m - 2)*IF(m = 3, 1, (m - 3)*F(m - 4))"


#: A complex quantity times its conjugate is its squared modulus.
CONJUGATE_PAIRS = [
    ("CONJ(z)*z", "ABS(z)^2"),
    ("z*CONJ(z) + 1", "ABS(z)^2 + 1"),
    ("CONJ(z)^2*z", "CONJ(z)*ABS(z)^2"),
    ("CONJ(z)*z^3", "z^2*ABS(z)^2"),
    ("1/(z*CONJ(z))", "1/ABS(z)^2"),
    # A quotient doesn't pair.
    ("CONJ(z)/z", "CONJ(z)/z"),
]


@pytest.mark.parametrize(("text", "expected"), CONJUGATE_PAIRS, ids=str)
def test_a_conjugate_pair_is_a_squared_modulus(text, expected):
    assert simp(text, declared("z :epsilon Complex")) == expected


#: A logarithm's modulus and phase parts join into the principal logarithm, which they
#: define for every nonzero argument.
POLAR_LOGARITHMS = [
    ("LN(ABS(x)) + #i*PHASE(x)", "LN(x)", None),
    ("2*LN(ABS(x)) + 2*#i*PHASE(x)", "2*LN(x)", None),
    ("LN(ABS(z)) + #i*PHASE(z) + 1", "LN(z) + 1", declared("z :epsilon Complex")),
    # The conjugate's logarithm is no logarithm of `x`.
    ("LN(ABS(x)) - #i*PHASE(x)", "LN(ABS(x)) - #i*PHASE(x)", None),
]


@pytest.mark.parametrize(("text", "expected", "context"), POLAR_LOGARITHMS, ids=str)
def test_a_logarithm_in_polar_parts_is_joined(text, expected, context):
    assert simp(text, context) == expected


# -- absolute values and signs ------------------------------------------------

#: A sum is written with one polynomial beside each piecewise factor, as a spline is:
#: SPLI_1.MTH's spline in SIGN form, CubicSpline_McDonald.dfw's in CHI form. `ABS(u)`
#: is `u*SIGN(u)` where `SIGN(u)` stands beside it.
COLLECTED_BY_PIECES = [
    ("x*SIGN(x) + SIGN(x)", "(x + 1)*SIGN(x)"),
    (
        "5*x^3*SIGN(x)/76 + 33*ABS(x)/76 + SIGN(x)/2",
        "(5*x^3 + 33*x + 38)*SIGN(x)/76",
    ),
    (
        "x^2*SIGN(x - 1) - 2*x*SIGN(x - 1) + SIGN(x - 2)*x + 3",
        "(x^2 - 2*x)*SIGN(x - 1) + x*SIGN(x - 2) + 3",
    ),
    ("t*CHI(4, t, 5, 1, 0) + CHI(4, t, 5, 1, 0)", "(t + 1)*CHI(4, t, 5, 1, 0)"),
    # One term per factor is left as it is.
    ("x*SIGN(x - 1) + SIGN(x)", "x*SIGN(x - 1) + SIGN(x)"),
]


@pytest.mark.parametrize(("text", "expected"), COLLECTED_BY_PIECES, ids=str)
def test_a_sum_is_collected_by_its_piecewise_factors(text, expected):
    assert simp(text) == expected


#: `ABS(u)`, `SIGN(u)` and `u` are related, so a product of two of them reduces to
#: whichever single form is shortest.
SIGNED = [
    ("ABS(x)*SIGN(x)", "x", None),
    ("ABS(x)/SIGN(x)", "x", None),
    ("x*SIGN(x)", "ABS(x)", None),
    ("x/ABS(x)", "SIGN(x)", None),
    ("ABS(x)/x", "SIGN(x)", None),
    ("SIGN(x)^2", "1", None),
    ("SIGN(x)^3", "SIGN(x)", None),
    ("1/SIGN(x)", "SIGN(x)", None),
    ("ABS(x)^2", "x^2", None),
    # The argument can be any expression, and other factors are left alone.
    ("ABS(SIN(x))*SIGN(SIN(x))", "SIN(x)", None),
    ("ABS(x - 1)/SIGN(x - 1)", "x - 1", None),
    ("y*ABS(x)*SIGN(x)", "x*y", None),
    ("ABS(x)*SIGN(y)", "ABS(x)*SIGN(y)", None),
    # A single one of the three, or a bare power, stays.
    ("ABS(x)", "ABS(x)", None),
    ("SIGN(x)", "SIGN(x)", None),
    ("x^3", "x^3", None),
    # A square is never negative but can be zero, which the sign distinguishes;
    # `SIGN(ABS(x))` would be no simpler.
    ("SIGN(x^2)", "SIGN(x^2)", None),
    ("SIGN(x^2 + 1)", "1", None),
    # A reciprocal has the sign of its denominator where defined. It is undefined
    # at zero, so `SIGN(1/x^2)` is 1 where `SIGN(x^2)` is not.
    ("SIGN(1/x)", "SIGN(x)", None),
    ("SIGN(x^(-3))", "SIGN(x)", None),
    ("SIGN(1/x^2)", "1", None),
    ("SIGN(1/ABS(x))", "1", None),
    ("SIGN(1/(x + y))", "SIGN(x + y)", None),
    ("SIGN(1/z)", "SIGN(1/z)", declared("z :epsilon Complex")),
    # A quotient with a zero denominator is undefined, even though SIGN(0)
    # is ±1. A declaration excluding zero makes these identities exact.
    ("ABS(x)*SIGN(x)", "x", POSITIVE_X),
    ("SIGN(x)^2", "1", POSITIVE_X),
    ("x/ABS(x)", "1", POSITIVE_X),
    # For complex `z` nothing folds: `SIGN(z)` is `z/|z|`, whose square is not one,
    # and sympy won't collect its product with `ABS(z)` either.
    ("ABS(z)*SIGN(z)", "SIGN(z)*ABS(z)", declared("z :epsilon Complex")),
    ("ABS(z)/SIGN(z)", "ABS(z)/SIGN(z)", declared("z :epsilon Complex")),
    ("SIGN(z)^2", "SIGN(z)^2", declared("z :epsilon Complex")),
    ("z/ABS(z)", "z/ABS(z)", declared("z :epsilon Complex")),
    # An odd increasing function keeps the sign of a real argument, and an even
    # function ignores its argument's absolute value. Neither holds for complex ones.
    ("SIGN(ATAN(x))", "SIGN(x)", None),
    ("SIGN(SINH(x))", "SIGN(x)", None),
    ("SIGN(x^3)", "SIGN(x)", None),
    ("SIGN(ATAN(x)^3)", "SIGN(x)", None),
    ("SIGN(x^2)", "SIGN(x^2)", None),
    # A logarithm is increasing and crosses zero at 1, which gives its sign where its
    # argument can't be negative. Elsewhere the logarithm may be complex.
    ("SIGN(LN(1 + COS(x)))", "SIGN(COS(x))", None),
    ("SIGN(LN(1 + SIN(x)))", "SIGN(SIN(x))", None),
    ("SIGN(LN(1 - COS(x)))", "-SIGN(COS(x))", None),
    ("SIGN(LN(2 + COS(x)))", "SIGN(COS(x) + 1)", None),
    ("SIGN(LN(ABS(x)))", "SIGN(ABS(x) - 1)", None),
    ("SIGN(LN(x^2))", "SIGN(x^2 - 1)", None),
    ("SIGN(LN(x^2 + 2))", "1", None),
    ("SIGN(LN(x))", "SIGN(x - 1)", POSITIVE_X),
    ("SIGN(LN(x))", "SIGN(LN(x))", None),
    ("SIGN(LN(x + 1))", "SIGN(LN(x + 1))", None),
    ("SIGN(LN(COS(x)))", "SIGN(LN(COS(x)))", None),
    ("SIGN(LN(COS(x) + 1/2))", "SIGN(LN((2*COS(x) + 1)/2))", None),
    # An exponential crosses 1 at zero.
    ("SIGN(#e^x - 1)", "SIGN(x)", None),
    ("SIGN(1 - #e^x)", "-SIGN(x)", None),
    ("SIGN(#e^z - 1)", "SIGN(#e^z - 1)", declared("z :epsilon Complex")),
    # Factors with the same sign need no bars between them, in one `ABS` or several.
    # The odd one out and unrelated factors keep theirs.
    ("ABS(x*ATAN(x))", "x*ATAN(x)", None),
    ("ABS(x^3*ATAN(x))", "x^3*ATAN(x)", None),
    ("ABS(x*ATAN(x^3))", "x*ATAN(x^3)", None),
    ("ABS(ATAN(x)/x)", "ATAN(x)/x", None),
    ("ABS(x)*ABS(ATAN(x))", "x*ATAN(x)", None),
    ("SQRT(x^2*ATAN(x)^2)", "x*ATAN(x)", None),
    ("ABS(x*ABS(x))", "x^2", None),
    ("ABS(x*ERF(x))", "x*ERF(x)", None),
    ("ABS(x*SINH(x))", "x*(#e^x - #e^(-x))/2", None),
    ("ABS(x*(#e^x - 1))", "x*(#e^x - 1)", None),
    ("ABS(x*(1 - #e^x))", "x*(#e^x - 1)", None),
    ("ABS(x*y*ATAN(x))", "x*ATAN(x)*ABS(y)", None),
    ("ABS(x*SIN(x))*ABS(SIN(x))", "SIN(x)^2*ABS(x)", None),
    ("ABS(x*ATAN(x)*ERF(x))", "ERF(x)*ATAN(x)*ABS(x)", None),
    # A factor that can't be negative comes out too.
    ("ABS(x*(1 + COS(x)))", "(COS(x) + 1)*ABS(x)", None),
    ("ABS(x*ATAN(x)*(1 + COS(x)))", "x*(COS(x) + 1)*ATAN(x)", None),
    # So does one that can't be negative where it is defined, below the line too,
    # whatever the other factors are. Its absolute value pairs with its argument.
    ("ABS(n/(m*ABS(m)))", "ABS(n)/m^2", None),
    ("ABS([3*n*m/ABS(m)^3, 4*n*m/ABS(m)^3])", "5*ABS(n)/m^2", None),
    ("ABS(n/ABS(m))", "ABS(n)/ABS(m)", None),
    ("ABS(x/ABS(x))", "1", None),
    ("ABS(n/(m*ABS(m)))", "ABS(n/m)/ABS(m)", declared("m :epsilon Complex")),
    ("ABS(m*ABS(m))", "ABS(m)^2", declared("m :epsilon Complex")),
    ("ABS(n/ABS(m)^3)", "ABS(n)/ABS(m)^3", declared("m :epsilon Complex")),
    ("ABS(z*(1 + COS(x)))", "(COS(x) + 1)*ABS(z)", declared("z :epsilon Complex")),
    # Unrelated signs stay together, and `ASIN` is complex off `[-1, 1]`.
    ("ABS(x*ATAN(y))", "ABS(x*ATAN(y))", None),
    ("ABS(x*SIN(x))", "ABS(x*SIN(x))", None),
    ("ABS(x*ASIN(x))", "ABS(x*ASIN(x))", None),
    ("ABS(ATAN(x))", "ABS(ATAN(x))", None),
    ("ABS(z*ATAN(z))", "ABS(z*ATAN(z))", declared("z :epsilon Complex")),
    ("COS(ABS(x))", "COS(x)", None),
    ("SIGN(ATAN(z))", "SIGN(ATAN(z))", declared("z :epsilon Complex")),
    ("COS(ABS(z))", "COS(ABS(z))", declared("z :epsilon Complex")),
]


@pytest.mark.parametrize(("text", "expected", "context"), SIGNED, ids=str)
def test_an_absolute_value_and_a_sign_are_one_quantity(text, expected, context):
    assert simp(text, context) == expected


# -- trigonometry -------------------------------------------------------------

TRIGONOMETRY = [
    ("SIN(pi/4)", "SQRT(2)/2", None),
    ("SIN(x)^2 + COS(x)^2", "1", None),
    ("SIN(t)^2 + COS(t)^2 + u^2049", "u^2049 + 1", None),
    ("TAN(x)*COT(x)", "1", None),
    ("SIN(x)^3 + SIN(x) + COS(x)^2*SIN(x)", "2*SIN(x)", None),
    ("SIN(6*x)/SIN(3*x)", "2*COS(3*x)", None),
    ("ATAN(2 + SQRT(3))", "5*pi/12", None),
    # The radicand is a square over the half angle; `COS(3)` is negative.
    ("SQRT((1 + COS(6))/2)", "-COS(3)", None),
    ("SQRT((1 + COS(y))/2)", "ABS(COS(y/2))", None),
    ("ATAN(1, 1)", "pi/4", None),
    # Complementary arcs of one argument sum to a right angle. `ACOT(t)` is
    # `pi/2 - ATAN(t)`, with values from 0 to `pi`, so the tangent pair
    # is a right angle whatever the sign of `t`, as in TRIG.DMO.
    ("ASIN(x) + ACOS(x)", "pi/2", None),
    ("ASEC(x) + ACSC(x)", "pi/2", None),
    ("2*ASIN(x) + 2*ACOS(x)", "pi", None),
    ("ASIN(x) + ACOS(x) + y", "y + pi/2", None),
    ("ASIN(x) + ACOS(x)", "90 DEG", Context(angle=Angle.DEGREE)),
    ("ACOT(t) + ATAN(t)", "pi/2", None),
    ("ATAN(t) + ACOT(t) + y", "y + pi/2", None),
    ("2*ACOT(t) + 2*ATAN(t)", "pi", None),
    ("ACOT(t) + ATAN(t)", "90 DEG", Context(angle=Angle.DEGREE)),
    ("ACOT(t) + ATAN(t)", "pi/2", declared("t :epsilon Real (-inf, 0)")),
    ("ACOT(-1)", "3*pi/4", None),
    ("ACOT(-1)", "135 DEG", Context(angle=Angle.DEGREE)),
    ("ACOT(-inf)", "pi", None),
    ("ACOT(x)", "pi/2 - ATAN(x)", None),
    ("ACOT(x^2) + ATAN(x^2)", "pi/2", None),
    ("ACOT(x^2 + 1) + ATAN(x^2 + 1)", "pi/2", None),
    ("ACOT(3) + ATAN(3)", "pi/2", None),
    ("ASIN(x) + ACOS(y)", "ASIN(x) + ACOS(y)", None),
    # An arc of a side ratio of a right triangle becomes a different arc, however
    # the hypotenuse is written. The root has a branch cut, so a complex argument
    # stays as it is.
    ("ASIN(x/SQRT(x^2 + 1))", "ATAN(x)", None),
    ("ASIN(-x/SQRT(x^2 + 1))", "-ATAN(x)", None),
    ("ASIN((x + 1)/SQRT(x^2 + 2*x + 2))", "ATAN(x + 1)", None),
    ("ASIN(x/SQRT(x^2 + 1))", "ASIN(x/SQRT(x^2 + 1))", COMPLEX_X),
    ("ATAN(x/SQRT(1 - x^2))", "ATAN(x/SQRT(1 - x^2))", COMPLEX_X),
    # The arc tangent is an arc sine only where `1 - x^2` is not negative: at `x = 2` it
    # is `-pi/2 - #i*LN(SQRT(3) + 2)`, a half turn from `ASIN(2)`. At `x = 1` and `x =
    # -1` the arc tangent is undefined.
    ("ATAN(x/SQRT(1 - x^2))", "ASIN(x)", declared("x :epsilon Real (-1, 1)")),
    ("ATAN(x/SQRT(1 - x^2))", "ASIN(x)", declared("x :epsilon Real [-1, 1]")),
    ("ATAN(COS(t)/SQRT(1 - COS(t)^2))", "ASIN(COS(t))", None),
    ("ATAN(x/SQRT(1 - x^2))", "ASIN(x)", declared("x :epsilon Real (0, 1)")),
    ("ATAN(x/SQRT(1 - x^2))", "ATAN(x/SQRT(1 - x^2))", None),
    ("ATAN(x/SQRT(1 - x^2)) - ASIN(x)", "ATAN(x/SQRT(1 - x^2)) - ASIN(x)", None),
    (
        "ATAN(x/SQRT(1 - x^2))",
        "ATAN(x/(SQRT(x + 1)*SQRT(1 - x)))",
        declared("x :epsilon Real (0, inf)"),
    ),
    ("ATAN(2/SQRT(1 - 2^2))", "-pi/2 - #i*LN(4*SQRT(3) + 7)/2", None),
    # The angle of a point on a circle about the origin is an arc of the other
    # coordinate over the radius, as in Trigonometry.dmo. `ATAN(y, x)` is
    # `-#i*LN((x + #i*y)/SQRT(x^2 + y^2))`, so this holds for every complex value, also
    # off the circle's real diameter: `ATAN(2, SQRT(-3))` is `ASIN(2)`.
    ("ATAN(x, SQRT(1 - x^2))", "ASIN(x)", None),
    ("ATAN(z, SQRT(1 - z^2))", "ASIN(z)", declared("z :epsilon Complex")),
    ("ATAN(2, SQRT(-3)) - ASIN(2)", "0", None),
    ("ATAN(SQRT(1 - x^2), x)", "ACOS(x)", None),
    ("ATAN(SQRT(-3), 2) - ACOS(2)", "0", None),
    ("ATAN(SQRT(-3), -2) - ACOS(-2)", "0", None),
    ("ATAN(x, SQRT(4 - x^2))", "ASIN(x/2)", None),
    ("ATAN(x, SQRT(a^2 - x^2))", "ASIN(x/a)", declared("a :epsilon Real (0, inf)")),
    ("ATAN(x + 1, SQRT(-x^2 - 2*x))", "ASIN(x + 1)", None),
    # Not where the radius may be 0 or depend on the coordinate.
    ("ATAN(x, SQRT(a^2 - x^2))", "ATAN(x, SQRT(a^2 - x^2))", None),
    ("ATAN(x, SQRT(x^2 - 1))", "ATAN(x, SQRT(x^2 - 1))", None),
    # The reciprocal arcs are defined as `ASEC(z) = ACOS(1/z)` and
    # `ACSC(z) = ASIN(1/z)` for any `z`, so need no domain. Neither appears in
    # answers.
    ("ASEC(1/x)", "ACOS(x)", None),
    ("ACSC(1/x)", "ASIN(x)", None),
    ("ASEC(1/x)", "ACOS(x)", COMPLEX_X),
    ("ASEC(x)", "ACOS(1/x)", None),
    # Angles related by a fractional factor cancel once written in terms of the
    # common angle. (An integer factor is `SIN(6*x)/SIN(3*x)` above.)
    ("1/(1 + TAN(a)*TAN(a/2))", "COS(a)", None),
    # The angle mode affects only how an angle is shown: trigonometric functions take
    # radians in either mode, and a rational multiple of pi is written in degrees.
    # Calculus is unaffected.
    ("SIN(45)", "SIN(45)", Context(angle=Angle.DEGREE)),
    ("ASIN(1/2)", "30 DEG", Context(angle=Angle.DEGREE)),
    ("SIN(2*x)", "SIN(2*x)", Context(angle=Angle.DEGREE)),
    ("SIN(x + y)", "SIN(x + y)", Context(angle=Angle.DEGREE)),
    ("ASIN(x)", "ASIN(x)", Context(angle=Angle.DEGREE)),
    ("ATAN(y, x)", "ATAN(y, x)", Context(angle=Angle.DEGREE)),
    ("DIF(SIN(x), x)", "COS(x)", Context(angle=Angle.DEGREE)),
    ("pi*COS(x)/180", "1 DEG*COS(x)", Context(angle=Angle.DEGREE)),
    ("INT(SIN(x), x)", "-COS(x)", Context(angle=Angle.DEGREE)),
    ("INT(1/(1 + x^2), x)", "ATAN(x)", Context(angle=Angle.DEGREE)),
    (
        "ASIN(SIN(x))",
        "(x - 180 DEG*FLOOR(x/pi + 1/2))*(-1)^FLOOR(x/pi + 1/2)",
        Context(angle=Angle.DEGREE),
    ),
    ("APPROX(SIN(x) + ASIN(y))", "SIN(x) + ASIN(y)", Context(angle=Angle.DEGREE)),
    ("APPROX(2*ASIN(y))", "2*ASIN(y)", Context(angle=Angle.DEGREE)),
    # A phase is an angle, in the same unit as the inverse trig functions.
    ("PHASE(x - #i)", "ATAN(x) - 90 DEG", Context(angle=Angle.DEGREE)),
    ("PHASE(x + #i*y)", "PHASE(x + #i*y)", COMPLEX_X),
    ("ATAN(1, x)", "ATAN(1, x)", COMPLEX_X),
    ("PHASE(#i)", "90 DEG", Context(angle=Angle.DEGREE)),
    ("PHASE(-1 - #i)", "-135 DEG", Context(angle=Angle.DEGREE)),
    # `deg` is pi/180 in either mode; in degree mode an angle in degrees stays one.
    ("SIN(45 deg)", "SQRT(2)/2", None),
    ("SIN(45 deg)", "SQRT(2)/2", Context(angle=Angle.DEGREE)),
    # `DEG` after an operand multiplies it by a degree, and binds to that operand.
    ("SIN(45 DEG)", "SQRT(2)/2", None),
    ("COS(60°)", "1/2", None),
    # Magda_2.dfw rotates a point through an angle given by its slope.
    ("COS(ATAN(1/3) - 9*pi/4)", "2*SQRT(5)/5", None),
    ("2*SIN(ATAN(1/3) - 9*pi/4)", "-2*SQRT(5)/5", None),
    ("TAN(pi/4 - ATAN(1/3))", "1/2", None),
    ("COS(pi/4 - ASIN(1/3))", "SQRT(2)/6 + 2/3", None),
    ("a/1 DEG", "180*a/pi", None),
    ("a/1 DEG", "a/deg", Context(angle=Angle.DEGREE)),
    ("45 deg", "45 DEG", Context(angle=Angle.DEGREE)),
    ("90 deg - pi/2", "0", Context(angle=Angle.DEGREE)),
    ("ATAN(1)/(1 deg)", "45", Context(angle=Angle.DEGREE)),
    ("pi/6", "30 DEG", Context(angle=Angle.DEGREE)),
    ("ATAN(2)", "ATAN(2)", Context(angle=Angle.DEGREE)),
    ("SIN(2*x)", "2*SIN(x)*COS(x)", Context(trigonometry=Direction.EXPAND)),
    # A product of expansions reduced by SIN(z)^2 + COS(z)^2 = 1 where that shortens it
    # multiplied out. Hawaii Figure 8.3 shows Derive's `r^2*COS(t)^2 - r^2/2` for the
    # first times r^2.
    ("COS(t + pi/4)*SIN(t + pi/4)", "COS(t)^2 - 1/2",
     Context(trigonometry=Direction.EXPAND)),
    ("COS(a + b)*COS(a - b)", "COS(a)^2 + COS(b)^2 - 1",
     Context(trigonometry=Direction.EXPAND)),
    ("SIN(a + b)*SIN(a - b)", "COS(b)^2 - COS(a)^2",
     Context(trigonometry=Direction.EXPAND)),
    # The two circle relations also apply to a constant and a variable.
    ("COS(x + 1)*SIN(x + 1)", "2*SIN(1)*COS(1)*COS(x)^2 + (2*COS(1)^2 - 1)*SIN(x)*COS(x)"
     " - SIN(1)*COS(1)", Context(trigonometry=Direction.EXPAND)),
    ("SIN(3*x)/SIN(x)", "3 - 4*SIN(x)^2", Context(trigonometry=Direction.EXPAND)),
    ("SIN(x)*COS(x)", "SIN(2*x)/2", Context(trigonometry=Direction.COLLECT)),
    ("COS(x)^2", "1 - SIN(x)^2", Context(trigpower=TrigPower.SINES)),
    ("SIN(x)^2", "1 - COS(x)^2", Context(trigpower=TrigPower.COSINES)),
    # The original has no secant, and leaves a reciprocal cosine power as typed.
    ("1/COS(x)^2", "1/COS(x)^2", None),
    ("1/COS(x)^4", "1/COS(x)^4", None),
    ("1/(4*COS(x)^4)", "1/(4*COS(x)^4)", None),
    ("COS(x)^-6", "1/COS(x)^6", None),
    ("SEC(x)^2", "1/COS(x)^2", None),
    ("1/COS(x)^3", "1/COS(x)^3", None),
    ("SIN(x)/COS(x)^2", "SIN(x)/COS(x)^2", None),
]


@pytest.mark.parametrize(("text", "expected", "context"), TRIGONOMETRY, ids=str)
def test_trigonometry(text, expected, context):
    assert simp(text, context) == expected


def test_an_arc_tangent_over_the_root_of_a_negative_radicand_is_no_arc_sine():
    """At `x = 2`, `ATAN(x/SQRT(1 - x^2))` is a half turn below `ASIN(x)`, so their
    difference stays undecided for a real `x` and is `-pi` there."""
    assert simp("ATAN(x/SQRT(1 - x^2)) - ASIN(x)") != "0"
    assert simp("APPROX(ATAN(2/SQRT(1 - 2^2)) - ASIN(2))") == "-3.141592653"


def test_a_sum_that_is_zero_by_the_pythagorean_identity_is_zero_however_large():
    """TENSOR1.DMO: a vector's length is invariant under a change of coordinates.

    `V` is transformed to spherical coordinates both as a covariant vector (by the
    transposed Jacobian) and as a contravariant one (by its inverse), and the product of
    the two is the length of `V` again. `trigsimp` leaves
    `c^2*(COS(t)^2 + SIN(t)^2 - 1)` and other terms; Derive gives 0.
    """
    jacobian = (
        "[[SIN(t)*COS(p), r*COS(t)*COS(p), -r*SIN(t)*SIN(p)],"
        " [SIN(t)*SIN(p), r*COS(t)*SIN(p), r*SIN(t)*COS(p)], [COS(t), -r*SIN(t), 0]]"
    )
    inverse = (
        "[[SIN(t)*COS(p), SIN(t)*SIN(p), COS(t)],"
        " [COS(t)*COS(p)/r, COS(t)*SIN(p)/r, -SIN(t)/r],"
        " [-SIN(p)/(r*SIN(t)), COS(p)/(r*SIN(t)), 0]]"
    )
    v = "[a*r*SIN(t)*COS(p), b, c]"
    assert simp(f"({jacobian}` . {v}) . ({inverse} . {v}) - {v} . {v}") == "0"


def test_of_two_equally_short_pythagorean_forms_the_one_with_fewer_terms_is_taken():
    # A Christoffel symbol of TENSOR1.DMO, next to entries with `SIN(theta)^2`.
    assert simp("-r*SIN(t)^2/2 + r*COS(t)^2/2 - r/2") == "-r*SIN(t)^2"


def test_a_tower_of_nested_trigonometric_calls_is_not_rationalized():
    # The third exact Newton step for COS(x) - x expands to thousands of
    # operations. Build the number directly and check the growth limit.
    x = sp.S.One
    for _ in range(3):
        x -= (sp.cos(x) - x) / (-sp.sin(x) - 1)
    assert _arithmetic(x) is None


def test_a_hyperbolic_function_of_a_trigonometric_one_keeps_the_latter():
    """Only the hyperbolic call is written over exponentials, not its argument, and a
    sum of exponentials outside any denominator is kept (Derive)."""
    assert simp("COSH(1/COS(x))") == "#e^(1/COS(x))/2 + #e^(-1/COS(x))/2"
    assert simp("#e^(1/x)/2 + #e^(-1/x)/2") == "#e^(1/x)/2 + #e^(-1/x)/2"
    assert simp("COSH(TAN(x))") == "#e^TAN(x)/2 + #e^(-TAN(x))/2"
    assert simp("3*SECH(SEC(x))") == "6*#e^(1/COS(x))/(#e^(2/COS(x)) + 1)"
    assert simp("STEP(x)") == "SIGN(x)/2 + 1/2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("SIN(x) + COS(x)", "SQRT(2)*SIN(x + pi/4)"),
        ("3*SIN(x) + 4*COS(x)", "5*SIN(x + ATAN(4/3))"),
    ],
    ids=str,
)
def test_collect_writes_a_sine_and_a_cosine_as_one_phase_shifted_sine(text, expected):
    # Our own rewrite, since fu's `TR10i` only collects equal coefficients.
    assert simp(text, Context(trigonometry=Direction.COLLECT)) == expected


def test_a_sine_a_multiple_of_a_quarter_turn_off_is_a_cosine_among_fractions():
    # Put over one denominator, the sum would make the cosine, its coefficients spread
    # over the terms again, no shorter, and it would stay a sine.
    text = (
        "29.17481610*SIN(pi/3*(t - 16.5)) + 209.0857058*SIN(pi/12*(t - 16.5))"
        " + 168.0206041*SIN(pi/12*(t - 8.5))"
    )
    assert simp(text) == (
        "291748161*COS(pi*t/3)/10000000 + 1045428529*SIN(pi*(t/12 - 11/8))/5000000"
        " + 1680206041*SIN(pi*(t/12 - 17/24))/10000000"
    )


def test_collect_finds_a_sum_that_identities_make_zero():
    # Written over multiple angles term by term, the sum would not show that it is 0.
    context = Context(trigonometry=Direction.COLLECT, trigpower=TrigPower.SINES)
    text = "8*COS(2*x)/SIN(2*x)^3 - 2/(SIN(x)^3*COS(x)) + 1/(SIN(x)^3*COS(x)^3)"
    assert simp(text, context) == "0"


#: Arctangents of numbers are summed via Gaussian integers: `ATAN(p/q)` is the
#: argument of `q + p*#i`, and a sum is a rational multiple of pi exactly when the
#: product lies on an axis or a diagonal.
ARC_TANGENT_SUMS = [
    # `ATAN(1)` is `pi/4`, and the other two make up the rest.
    ("ATAN(1) + ATAN(2) + ATAN(3)", "pi", None),
    ("ATAN(2) + ATAN(3)", "3*pi/4", None),
    ("ATAN(1/2) + ATAN(1/3)", "pi/4", None),
    ("ATAN(-2) + ATAN(-3)", "-3*pi/4", None),
    ("ATAN(2) - ATAN(1/3)", "pi/4", None),
    # Machin's formula and its relatives, multiples and all.
    ("4*ATAN(1/5) - ATAN(1/239)", "pi/4", None),
    ("ATAN(1/2) + ATAN(1/5) + ATAN(1/8)", "pi/4", None),
    ("2*ATAN(1/3) + ATAN(1/7)", "pi/4", None),
    ("5*ATAN(1/7) + 2*ATAN(3/79)", "pi/4", None),
    ("2*ATAN(2) + ATAN(4/3)", "pi", None),
    # A long sum is reduced as a whole: the product is a positive rational and no
    # factor wraps it around, so the sum is 0.
    (
        "ATAN(7) + ATAN(5) + ATAN(7/9) + ATAN(18/49) + ATAN(3/10) - ATAN(2/5)"
        " - ATAN(23/41) - ATAN(19/17) - ATAN(27/11) - ATAN(5/2)",
        "0",
        None,
    ),
    (
        "(ATAN(7) + ATAN(5) + ATAN(7/9) + ATAN(18/49) + ATAN(3/10) - ATAN(2/5)"
        " - ATAN(23/41) - ATAN(19/17) - ATAN(27/11) - ATAN(5/2) - 2*pi)/(2*pi)",
        "-1",
        None,
    ),
    (
        "x + ATAN(7) + ATAN(5) + ATAN(7/9) + ATAN(18/49) + ATAN(3/10) - ATAN(2/5)"
        " - ATAN(23/41) - ATAN(19/17) - ATAN(27/11) - ATAN(1/3)",
        "x + ATAN(13/11)",
        None,
    ),
    # The part that sums to a multiple of pi is reduced, the rest stays.
    ("ATAN(2) + ATAN(3) + ATAN(1/7)", "3*pi/4 + ATAN(1/7)", None),
    ("ATAN(1/2) + ATAN(1/3) + x", "x + pi/4", None),
    ("y*ATAN(1/2) + y*ATAN(1/3)", "pi*y/4", None),
    ("ATAN(1/2) + ATAN(1/3)", "45 DEG", Context(angle=Angle.DEGREE)),
    # Otherwise a sum becomes one arctangent only if its argument is no larger than
    # the ones it replaces.
    ("ATAN(1/3) + ATAN(1/7)", "ATAN(1/2)", None),
    ("ATAN(1/2) + ATAN(1/4)", "ATAN(1/2) + ATAN(1/4)", None),
    ("ATAN(2) + ATAN(4)", "ATAN(4) + ATAN(2)", None),
    ("3*ATAN(1/5)", "3*ATAN(1/5)", None),
    # `ATAN(u) + ATAN(1/u)` is a right angle with the sign of `u`, for real `u`.
    ("ATAN(x) + ATAN(1/x)", "pi*SIGN(x)/2", None),
    ("ATAN(x/y) + ATAN(y/x)", "pi*SIGN(x/y)/2", None),
    ("2*ATAN(x) + 2*ATAN(1/x)", "pi*SIGN(x)", None),
    ("ATAN(x^2) + ATAN(1/x^2)", "pi/2", None),
    ("ATAN(z) + ATAN(1/z)", "ATAN(1/z) + ATAN(z)", declared("z :epsilon Complex")),
]


@pytest.mark.parametrize(("text", "expected", "context"), ARC_TANGENT_SUMS, ids=str)
def test_arctangents_of_numbers_add_up(text, expected, context):
    assert simp(text, context) == expected


#: Sines and cosines of integer multiples of one angle are reduced together and
#: compared in frequency and polynomial coordinates.
MULTIPLE_ANGLES = [
    # `trigsimp` rewrites only the last term and leaves the sum half done.
    ("SIN(x)^6 + COS(x)^6 + 3*SIN(x)^2*COS(x)^2", "1"),
    ("SIN(x)^4 - COS(x)^4", "-COS(2*x)"),
    ("COS(2*x) + 2*SIN(x)^2", "1"),
    ("SIN(3*x) + 4*SIN(x)^3", "3*SIN(x)"),
    ("SIN(2*x)*COS(x) - COS(2*x)*SIN(x)", "SIN(x)"),
    # A quotient that cancels to a polynomial is cancelled even if that is no
    # shorter, and becomes a sum of multiples.
    ("SIN(3*x)/SIN(x)", "2*COS(2*x) + 1"),
    ("COS(3*x)/COS(x)", "2*COS(2*x) - 1"),
    ("SIN(5*x)/SIN(x)", "2*COS(2*x) + 2*COS(4*x) + 1"),
    ("(COS(x) + COS(3*x))/COS(2*x)", "2*COS(x)"),
    ("SIN(3*x)/SIN(x) + 1", "4*COS(x)^2"),
    # One nonconstant column in the series instead of two fourth powers.
    ("SIN(x)^4 + COS(x)^4", "COS(4*x)/4 + 3/4"),
    ("SIN(x)*COS(2*x)", "SIN(x)*COS(2*x)"),
    ("SIN(3*x)/SIN(y)", "SIN(3*x)/SIN(y)"),
]


@pytest.mark.parametrize(("text", "expected"), MULTIPLE_ANGLES, ids=str)
def test_calls_of_multiples_of_one_angle_reduce_together(text, expected):
    assert simp(text) == expected


#: A trig function of a small multiple of an arc becomes algebraic via the
#: multiple-angle formulas.
ARC_MULTIPLES = [
    ("SIN(2*ACOS(x))", "2*x*SQRT(1 - x^2)"),
    ("SIN(2*ASIN(x))", "2*x*SQRT(1 - x^2)"),
    ("COS(2*ASIN(x))", "1 - 2*x^2"),
    ("COS(3*ACOS(x))", "4*x^3 - 3*x"),
    ("SIN(2*ATAN(x))", "2*x/(x^2 + 1)"),
    ("TAN(2*ATAN(x))", "2*x/(1 - x^2)"),
    ("SIN(-2*ACOS(x))", "-2*x*SQRT(1 - x^2)"),
    # Above the multiple limit the call stays.
    ("SIN(5*ACOS(x))", "SIN(5*ACOS(x))"),
    # An arc of a real rational number expands to a much larger multiple: the value is
    # a power of `2 + 3*#i` over one of `SQRT(13)`.
    ("SIN(5*ATAN(3/2))", "-597*SQRT(13)/2197"),
    ("COS(5*ATAN(3/2))", "122*SQRT(13)/2197"),
    ("TAN(5*ATAN(3/2))", "-597/122"),
    ("SIN(5*ATAN(-3/2))", "597*SQRT(13)/2197"),
    ("SIN(5*ATAN(1/2))", "41*SQRT(5)/125"),
    ("COS(5*ACOS(1/3))", "241/243"),
    ("SIN(5*ACOS(-1/3))", "-22*SQRT(2)/243"),
    ("SIN(5*ASIN(1/3))", "241/243"),
    ("COS(5*ASIN(1/3))", "-22*SQRT(2)/243"),
    ("SIN(64*ATAN(1/2))", "-22940770664883067253376/23283064365386962890625"),
    ("SIN(65*ATAN(1/2))", "SIN(65*ATAN(1/2))"),
]


@pytest.mark.parametrize(("text", "expected"), ARC_MULTIPLES, ids=str)
def test_a_call_of_a_multiple_of_an_arc_is_algebraic(text, expected):
    assert simp(text) == expected


#: Sums and products of trig values at rational multiples of pi that are rational or
#: quadratic, as their minimal polynomial proves.
TRIGONOMETRIC_CONSTANTS = [
    ("COS(pi/7) - COS(2*pi/7) + COS(3*pi/7)", "1/2"),
    ("COS(2*pi/7) + COS(4*pi/7) + COS(6*pi/7)", "-1/2"),
    ("COS(pi/9)*COS(2*pi/9)*COS(4*pi/9)", "1/8"),
    ("COS(pi/7)*COS(2*pi/7)*COS(3*pi/7)", "1/8"),
    ("SIN(pi/7)*SIN(2*pi/7)*SIN(3*pi/7)", "SQRT(7)/8"),
    ("TAN(pi/7)*TAN(2*pi/7)*TAN(3*pi/7)", "SQRT(7)"),
    ("TAN(pi/9)*TAN(2*pi/9)*TAN(4*pi/9)", "SQRT(3)"),
    ("COS(pi/11) + COS(3*pi/11) + COS(5*pi/11) + COS(7*pi/11) + COS(9*pi/11)", "1/2"),
    # Alongside a variable, in a sum or a product.
    ("x + COS(pi/9)*COS(2*pi/9)*COS(4*pi/9)", "x + 1/8"),
    ("x*COS(pi/9)*COS(2*pi/9)*COS(4*pi/9)", "x/8"),
    # A value of higher degree is no simpler, and stays.
    ("SIN(pi/7) + SIN(2*pi/7)", "COS(3*pi/14) + SIN(pi/7)"),
    ("2*COS(pi/7)", "2*COS(pi/7)"),
    ("SIN(1)*COS(2)", "SIN(1)*COS(2)"),
]


@pytest.mark.parametrize(("text", "expected"), TRIGONOMETRIC_CONSTANTS, ids=str)
def test_a_trigonometric_constant_is_written_as_the_number_it_is(text, expected):
    assert simp(text) == expected


def test_a_trigonometric_constant_of_high_degree_is_rejected_quickly():
    # GRAPHICS.MTH's ISOMETRICS with 25 panels evaluates such sums at every point. The
    # value has degree 20, so it stays, but finding that out mustn't take seconds.
    start = time.perf_counter()
    assert simp("(SIN(4*pi/25) + COS(4*pi/25))/2") == "COS(4*pi/25)/2 + SIN(4*pi/25)/2"
    assert simp("-SIN(4*pi/23)/2 - COS(4*pi/23)/2") == "-SIN(4*pi/23)/2 - COS(4*pi/23)/2"
    assert time.perf_counter() - start < 3


#: Roots, each written as its value alone decides (see `engine.roots`).
ROOTS = [
    # Split: positive factors come out, with the content of a sum and its denominator.
    ("SQRT(3*x^2 - 3)", "SQRT(3)*SQRT(x^2 - 1)"),
    ("SQRT(3)*SQRT(x^2 - 1)", "SQRT(3)*SQRT(x^2 - 1)"),
    ("SQRT(3*x^2 - 3) + y", "SQRT(3)*SQRT(x^2 - 1) + y"),
    ("SQRT(x^4 + 3*x^2 + 2)", "SQRT(x^2 + 1)*SQRT(x^2 + 2)"),
    ("SQRT(x^2 + 1)*SQRT(x^2 + 2)", "SQRT(x^2 + 1)*SQRT(x^2 + 2)"),
    ("SQRT(4 - SIN(x)^2) + y", "SQRT(2 - SIN(x))*SQRT(SIN(x) + 2) + y"),
    ("SQRT(768*x + 1280)", "16*SQRT(3*x + 5)"),
    ("SQRT(4*x + 4*y)", "2*SQRT(x + y)"),
    ("SQRT(-4*x - 8)", "2*SQRT(-x - 2)"),
    ("1/SQRT(4*x + 8)", "1/(2*SQRT(x + 2))"),
    ("(4*x + 8)^(3/2)", "8*(x + 2)^(3/2)"),
    ("(27*x + 54)^(2/3)", "9*(x + 2)^(2/3)"),
    ("(16*x + 32)^(1/3)", "2*2^(1/3)*(x + 2)^(1/3)"),
    ("SQRT(8*x^2 + 8)", "2*SQRT(2)*SQRT(x^2 + 1)"),
    ("SQRT(4*x + 8) - 2*SQRT(x + 2)", "0"),
    ("SQRT(x/4 + 1)", "SQRT(x + 4)/2"),
    ("SQRT(x/4 + 1/2)", "SQRT(x + 2)/2"),
    ("SQRT(x^2/9 + 1/3)", "SQRT(x^2 + 3)/3"),
    ("SQRT(3*SQRT(2) - 3)", "SQRT(3)*SQRT(SQRT(2) - 1)"),
    ("SQRT(3)*SQRT(SQRT(2) - 1)", "SQRT(3)*SQRT(SQRT(2) - 1)"),
    ("2^(1/3)*(3*SQRT(3) + 5)^(1/3)", "SQRT(3) + 1"),
    # Powers of real factors, below the line too.
    ("SQRT(x^3)", "SQRT(x)*ABS(x)"),
    ("SQRT(1 + 1/x^2)", "SQRT(x^2 + 1)/ABS(x)"),
    ("SQRT((x + 1)/y^2)", "SQRT(x + 1)/ABS(y)"),
    ("ABS(x/y^4)", "ABS(x)/y^4"),
    ("(x^3)^(1/3)", "(x^3)^(1/3)"),
    # The Lagrange optimum of EXTREM_aus_Buch.DFW and the conic of CONICS.MTH.
    (
        "SQRT(100*pi + 100*(9*pi - 110)^2/(11*(220 - 7*pi)))",
        "20*SQRT(11)*(pi + 55)/(11*SQRT(220 - 7*pi))",
    ),
    (
        "5*SIN(ASIN(w/(4*w - 5)) - pi/2)/(4*COS(ASIN(w/(4*w - 5)) - pi/2) - 1)",
        "-SQRT(5)*SQRT(3*w^2 - 8*w + 5)*SIGN(4*w - 5)",
    ),
    # A quotient of unknown sign is one radicand; a negative one leaves `#i`.
    ("SQRT(a/b + 1)", "SQRT((a + b)/b)"),
    ("SQRT(-x^2 - 1)", "#i*SQRT(x^2 + 1)"),
    ("(-x^2 - 1)^(1/3)", "(-x^2 - 1)^(1/3)"),
    ("SQRT(2*a + 2*#i*b)", "SQRT(2)*SQRT(a + #i*b)"),
    ("SQRT(4*a + 4*#i*b) - 2*SQRT(a + #i*b)", "0"),
    ("SQRT(2*a + 2*#i*b)/SQRT(a + #i*b)", "SQRT(2)"),
    ("SQRT(4*a + 4*#i*b) + SQRT(a + #i*b)", "3*SQRT(a + #i*b)"),
    # One radicand has one spelling, so equal roots meet: the intersection of a ray and a
    # circle in CONICS_1.DFW.
    ("SQRT(x^2 - 1)/SQRT((x - 1)*(x + 1))", "1"),
    ("SQRT((2*d - m + r)*(m + r))/SQRT(2*d*(m + r) - m^2 + r^2)", "1"),
    (
        "(m*SQRT(d*(2*m + 2*r) - m^2 + r^2) - r*SQRT((2*d - m + r)*(m + r))*(d - m)"
        "/(d + r))/SQRT(d*(2*m + 2*r) - m^2 + r^2)",
        "m - r + r*(m + r)/(d + r)",
    ),
    ("SQRT(x^2 - 1)*SQRT((x - 1)*(x + 1))", "x^2 - 1"),
    ("SQRT(3*x + 3)*SQRT(x + 1)", "SQRT(3)*(x + 1)"),
    ("SQRT(4*x + 4)/SQRT(6*x + 6)", "SQRT(6)/3"),
    ("SQRT(x^2 - 1)/SQRT(x^2 + 1)", "SQRT(x^2 - 1)/SQRT(x^2 + 1)"),
    ("(x - 1)*SQRT(1 - x)", "-(1 - x)^(3/2)"),
    ("(x + a)/SQRT((x + a)/a)", "a*SQRT((x + a)/a)"),
    # Radicands whose ratio has a known sign are written over one.
    ("SQRT(x)*SQRT(-x)", "#i*ABS(x)"),
    ("SQRT(x)/SQRT(-x)", "-#i*SIGN(x)"),
    ("SQRT(x)*SQRT(1/x)", "SIGN(x)"),
    ("SQRT(x)/SQRT(1/x)", "ABS(x)"),
    # Radicands never both negative are joined, or never `x > 0` over `y < 0`.
    ("SQRT(s)*SQRT(1 - 1/s)", "SQRT(s - 1)"),
    ("SQRT(x)*SQRT(1 - x)", "SQRT(x - x^2)"),
    ("SQRT(s - 1)/SQRT((s - 1)/s)", "SQRT(s)"),
    ("SQRT(x - 1)/SQRT(x^2 - x)", "SQRT(1/x)"),
    ("DIF(ASIN(1/SQRT(s)), s)", "-1/(2*s*SQRT(s - 1))"),
    (
        "DIF(-s*ATAN(SQRT(s - 1))/2 + s*ASIN(1/SQRT(s))/2 + SQRT(s - 1), s)",
        "ASIN(1/SQRT(s))/2 - ATAN(SQRT(s - 1))/2",
    ),
    # Joined, these would be wrong: below -1, for -1 < x < 0, and for positive `a` and
    # negative `b`.
    ("SQRT(x - 1)*SQRT(x + 1)", "SQRT(x + 1)*SQRT(x - 1)"),
    ("SQRT(x + 1)/SQRT((x + 1)/x)", "SQRT(x + 1)/SQRT((x + 1)/x)"),
    ("SQRT(a)/SQRT(a/b)", "SQRT(a)/SQRT(a/b)"),
    ("SQRT(a)*SQRT(b/a)", "SQRT(a)*SQRT(b/a)"),
]


@pytest.mark.parametrize(("text", "expected"), ROOTS, ids=str)
def test_a_root_is_written_in_one_form(text, expected):
    assert simp(text) == expected


#: Quotients whose denominator is a root of what depends on a sign keep theirs: sympy's
#: `radsimp` takes `ABS(x)` for `x` in it.
SIGNED_QUOTIENTS = [
    ("x/(x^4 + x^2)^(1/4)", "x/((x^2 + 1)^(1/4)*SQRT(ABS(x)))"),
    ("x^3/(x^4 + x^2)^(3/4)", "x^3/((x^2 + 1)^(3/4)*ABS(x)^(3/2))"),
    ("x*y/(x^4 + x^2)^(1/4)", "x*y/((x^2 + 1)^(1/4)*SQRT(ABS(x)))"),
    ("(x + 1)/SQRT(ABS(x) + 1)", "(x + 1)/SQRT(ABS(x) + 1)"),
    ("x/(3*SQRT(ABS(x)))", "x/(3*SQRT(ABS(x)))"),
    ("x^3/ABS(x)^(3/2)", "x^3/ABS(x)^(3/2)"),
    ("1/SQRT(x*ABS(x))", "1/(SQRT(x)*SQRT(ABS(x)))"),
]


@pytest.mark.parametrize(("text", "expected"), SIGNED_QUOTIENTS, ids=str)
def test_a_quotient_over_a_root_of_a_magnitude_keeps_its_sign(text, expected):
    assert simp(text) == expected


#: `SQRT(u)*SQRT(v)` is not `SQRT(u*v)` where both are negative, and rationalized, the
#: third would be undefined at `x = y = 1`, where it is `1/2`.
QUOTIENTS_OF_TWO_ROOTS = [
    (
        "1/(SQRT(ATAN(x)) + 1/SQRT(SIN(x)))",
        "SQRT(SIN(x))/(SQRT(SIN(x))*SQRT(ATAN(x)) + 1)",
    ),
    (
        "1/(x*SQRT(SIN(x)) + 1/SQRT(ATAN(x)))",
        "SQRT(ATAN(x))/(x*SQRT(SIN(x))*SQRT(ATAN(x)) + 1)",
    ),
    ("1/(1 + 1/(SQRT(x)*SQRT(y)))", "SQRT(x)*SQRT(y)/(SQRT(x)*SQRT(y) + 1)"),
    (
        "1/(1 + 1/(SQRT(x - 1)*SQRT(x + 1)))",
        "SQRT(x + 1)*SQRT(x - 1)/(SQRT(x + 1)*SQRT(x - 1) + 1)",
    ),
]


def test_a_quotient_is_rationalized_whatever_roots_are_added_to_it():
    quotient = "1/(SQRT(x + 1) - SQRT(x))"
    assert simp(quotient) == "SQRT(x + 1) + SQRT(x)"
    assert simp(f"{quotient} + SQRT(y)") == "SQRT(x + 1) + SQRT(x) + SQRT(y)"


@pytest.mark.parametrize(("text", "expected"), QUOTIENTS_OF_TWO_ROOTS, ids=str)
def test_the_roots_of_a_quotient_are_not_joined(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    ROOTS + SIGNED_QUOTIENTS + QUOTIENTS_OF_TWO_ROOTS,
    ids=str,
)
def test_the_form_of_a_root_keeps_its_value(text, expected):
    """At negative, small and large values, where the branches of the roots differ."""
    samples = [sp.Rational(p, q) for p, q in ((-7, 5), (-2, 7), (1, 3), (5, 2))]
    given, answer = (to_sympy(parse(t), Context()).doit() for t in (text, expected))
    symbols = sorted(given.free_symbols | answer.free_symbols, key=str)
    for values in itertools.product(samples, repeat=len(symbols)):
        point = dict(zip(symbols, values))
        difference = complex((given - answer).xreplace(point).evalf(30))
        assert abs(difference) < 1e-20, point


#: Under Branch Any a power comes out of a root without bars, wherever a root is written.
ROOTS_UNDER_ANY = [
    ("SQRT(x^2 - 1)*SQRT(x - 1)", "SQRT(x + 1)*(x - 1)"),
    ("SQRT(x)*SQRT(-x)", "#i*x"),
    ("SQRT(x - y)*SQRT(y - x)", "#i*(x - y)"),
    ("SQRT(x - 1)/SQRT(1 - x)", "#i"),
    ("SQRT(1 + 1/x^2)", "SQRT(x^2 + 1)/x"),
    ("SQRT(3*x^3 + 3*x^2)", "SQRT(3)*x*SQRT(x + 1)"),
]


@pytest.mark.parametrize(("text", "expected"), ROOTS_UNDER_ANY, ids=str)
def test_a_root_under_branch_any_leaves_no_bars(text, expected):
    context = Context(branch=Branch.ANY)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_a_root_of_a_decimal_order_is_left_as_typed():
    """`0.3333333333` is a root of order 10^10, whose numbers are not raised to it."""
    assert simp("(0.5*x + 1)^0.3333333333") == "(x/2 + 1)^(3333333333/10000000000)"
    assert simp("2^0.3333333333*3^0.2222222222*x/5") == (
        "2^(3333333333/10000000000)*3^(1111111111/5000000000)*x/5"
    )


#: Decimals show a root with its content in it, as it was typed.
DECIMAL_ROOTS = [
    ("SQRT(2.5*x + 1)", "SQRT(2.5*x + 1)"),
    ("SQRT(0.1234567*x + 0.7654321)", "SQRT(0.1234567*x + 0.7654321)"),
    ("(1.5 + 1/x)^(-3/2)", "1/((1.5*x + 1)/x)^(1.5)"),
    ("SQRT(8*x + 4)", "2*SQRT(2*x + 1)"),
]


@pytest.mark.parametrize(("text", "expected"), DECIMAL_ROOTS, ids=str)
def test_a_root_shown_in_decimals_keeps_its_content(text, expected):
    assert approx(parse(text)).text == expected
    assert approx(parse(expected)).text == expected


#: A radicand, or any argument, is reduced by `SIN(z)^2 + COS(z)^2 = 1` as it would be
#: on its own: the speed along a curve of VIVPROJ.dfw (Derive User Group Newsletter 28).
REDUCED_ARGUMENTS = [
    ("SIN((x^2-1)/(x-1))^2+COS(x+1)^2", "1"),
    ("SIN(SQRT(3+2*SQRT(2)))^2+COS(1+SQRT(2))^2", "1"),
    (
        "SQRT(1024*COS(t)^6 + 1024*SIN(t)^6 - 3072*SIN(t)^4 + 2304*SIN(t)^2 + 1024)",
        "16*SQRT(3*COS(t)^2 + 5)",
    ),
    (
        "1/SQRT(1024*COS(t)^6 + 1024*SIN(t)^6 - 3072*SIN(t)^4 + 2304*SIN(t)^2 + 1024)",
        "1/(16*SQRT(3*COS(t)^2 + 5))",
    ),
    (
        "LN(1024*COS(t)^6 + 1024*SIN(t)^6 - 3072*SIN(t)^4 + 2304*SIN(t)^2 + 1024)",
        "LN(256*(3*COS(t)^2 + 5))",
    ),
    (
        "ABS(1024*COS(t)^6 + 1024*SIN(t)^6 - 3072*SIN(t)^4 + 2304*SIN(t)^2 + 1024)",
        "768*COS(t)^2 + 1280",
    ),
    (
        "ABS(CROSS(DIF([2 + 2*COS(2*t), 2*SIN(2*t), 4*SIN(t)], t),"
        " DIF([2 + 2*COS(2*t), 2*SIN(2*t), 4*SIN(t)], t, 2)))",
        "16*SQRT(3*COS(t)^2 + 5)",
    ),
]


@pytest.mark.parametrize(("text", "expected"), REDUCED_ARGUMENTS, ids=str)
def test_a_radicand_is_reduced_by_the_pythagorean_identity(text, expected):
    assert simp(text) == expected


#: A sine or cosine at a rational multiple of pi past the first octant is the cofunction
#: of the complement, and a denominator with many factors of two isn't expanded into
#: nested roots. RANDOM_NORMAL in MISC.MTH takes such cosines of `2*pi*RANDOM(1)`.
OCTANT_ANGLES = [
    ("COS(pi*204285811/536870912)", "SIN(64149645*pi/536870912)"),
    ("SIN(pi*204285811/536870912)", "COS(64149645*pi/536870912)"),
    ("TAN(pi*204285811/536870912)", "TAN(204285811*pi/536870912)"),
    ("-COS(5*pi/14)", "-SIN(pi/7)"),
    ("COS(pi/128)", "COS(pi/128)"),
    ("COS(pi/8)", "SQRT(SQRT(2) + 2)/2"),
]


@pytest.mark.parametrize(("text", "expected"), OCTANT_ANGLES, ids=str)
def test_a_trigonometric_value_is_written_within_the_first_octant(text, expected):
    assert simp(text) == expected


#: An arcsine or arccosine of a real number with magnitude above one is complex, and
#: is written in rectangular form, as are `ACOSH(1/2)` and `ATANH(2)`.
ARCS_OFF_THE_LINE = [
    ("ASIN(2)", "pi/2 - #i*LN(SQRT(3) + 2)"),
    ("ASIN(-2)", "-pi/2 + #i*LN(SQRT(3) + 2)"),
    ("ACOS(2)", "#i*LN(SQRT(3) + 2)"),
    ("ACOS(-2)", "pi - #i*LN(SQRT(3) + 2)"),
    ("ASEC(1/2)", "#i*LN(SQRT(3) + 2)"),
    ("ACSC(-1/3)", "-pi/2 + #i*LN(2*SQRT(2) + 3)"),
    ("ASIN(SQRT(2))", "pi/2 - #i*LN(SQRT(2) + 1)"),
    ("ACOSH(1/2)", "#i*pi/3"),
    ("ATANH(2)", "LN(3)/2 - #i*pi/2"),
    ("ASIN(1/3)", "ASIN(1/3)"),
    ("ASIN(1)", "pi/2"),
]


@pytest.mark.parametrize(("text", "expected"), ARCS_OFF_THE_LINE, ids=str)
def test_an_arc_off_the_real_line_is_written_in_rectangular_form(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("COS(ACOS(-2)/3)", "COS(pi/3 - #i*LN(SQRT(3) + 2)/3)"),
        ("COS(ACOS(-3)/4)", "COS(pi/4 - #i*LN(2*SQRT(2) + 3)/4)"),
        ("COS(ACOS(-2)/3)^2", "COS(pi/3 - #i*LN(SQRT(3) + 2)/3)^2"),
        ("SEC(pi/3 - #i*LN(3)/3)", "1/COS(pi/3 - #i*LN(3)/3)"),
        ("COS(pi/3 - #i*LN(3)/3)", None),
        ("SIN(ACOS(-2)/3)", None),
        ("TAN(ACOS(-2)/3)", None),
        ("COSH(LN(3)/3 + #i*pi/3)", None),
        ("COSH(LN(3)/3 + pi/3)", None),
        ("SQRT(3)*COS(ACOS(-2)/3) + SIN(ACOS(-2)/3)", None),
    ],
)
def test_a_call_of_a_complex_angle_keeps_its_value(text, expected):
    """`COS(pi/3 - #i*u)` is `COSH(u + #i*pi/3)`, not `COSH(u + pi/3)`."""
    answer = simplify(parse(text), Context())
    if expected is not None:
        assert answer.text == expected
        assert simp(answer.text) == expected
    typed, written = (
        complex(to_sympy(node, Context()).evalf(30))
        for node in (parse(text), answer.node)
    )
    assert abs(typed - written) < 1e-20


# -- logarithms and exponentials ----------------------------------------------

LOGARITHMS = [
    ("EXP(LN(x))", "x", None),
    ("LN(#e^3)", "3", None),
    ("#e^(#i*pi)", "-1", None),
    ("LOG(8, 2)", "3", None),
    ("#e^(2*LN(x))", "x^2", None),
    # The logarithm at zero is `-inf`, not an unsigned pole infinity; a base below
    # one flips the sign.
    ("LN(0)", "-inf", None),
    ("LN(0) + 1", "-inf", None),
    ("LN(1 - 1)", "-inf", None),
    ("EXP(LN(0))", "0", None),
    ("LOG(0)", "-inf", None),
    ("LOG(0, 10)", "-inf", None),
    ("LOG(0, 1/2)", "inf", None),
    ("VECTOR(LN(k), k, 0, 1)", "[-inf, 0]", None),
    # `e` and `i` are ordinary variables; only `#e` and `#i` are the constants.
    ("LN(e)", "LN(e)", None),
    ("i^2", "i^2", None),
    # Auto collects a sum of logarithms into one and splits a logarithm of a
    # power. The latter is done even though it is
    # longer, just as `SQRT(12)` becomes `2*SQRT(3)`. Collect keeps the power.
    ("LN(256)", "8*LN(2)", None),
    ("8*LN(2)", "8*LN(2)", None),
    ("LN(256)", "LN(256)", Context(logarithm=Direction.COLLECT)),
    ("LN(4/9)", "2*LN(2/3)", None),
    # An argument that is not a perfect power stays, and a sum still collects into
    # one: Derive answers `LN(40)`.
    ("LN(12)", "LN(12)", None),
    ("3*LN(2) + LN(5)", "LN(40)", None),
    # The power rule `k*LN(a) = LN(a^k)` is the manual's for rational `k` only, so a
    # variable coefficient stays outside, in Auto as in Collect (Derive). Terms with
    # the same coefficient still add up.
    ("LN(3)*x + LN(5)", "LN(3)*x + LN(5)", None),
    ("LN(3)*x + LN(5)", "LN(3)*x + LN(5)", Context(logarithm=Direction.COLLECT)),
    ("pi*LN(2) + LN(3)", "pi*LN(2) + LN(3)", None),
    ("LN(2)*LN(3) + LN(5)", "LN(5) + LN(2)*LN(3)", None),
    ("x*LN(2) + x*LN(3)", "LN(6)*x", None),
    # The rule requires a nonnegative base, or an exponent with magnitude below one.
    ("LN(x^3)", "LN(x^3)", None),
    ("LN(x^8)", "8*LN(ABS(x))", None),
    ("LN(x^8)", "8*LN(x)", declared("x :epsilon Real [0, inf)")),
    ("LN(SQRT(z))", "LN(z)/2", None),
    # An even power of a real argument is that power of its absolute value, so it
    # splits as well; an odd power and a complex argument stay.
    ("LN(x^(-2))", "-2*LN(ABS(x))", None),
    ("LN(x^(-3))", "LN(1/x^3)", None),
    ("LN(x^2) + LN(x^4)", "6*LN(ABS(x))", None),
    ("LN((x^2 + 1)^2)", "2*LN(x^2 + 1)", None),
    ("LN(x^2)/LN(x^(-2))", "-1", None),
    # A product that is a power as a whole splits the same way, and so does a
    # polynomial that factors into one. `2*x^2` and `x^2*y` aren't powers.
    ("LN(4*x^2)", "2*LN(2*ABS(x))", None),
    ("LN(x^2/4)", "2*LN(ABS(x)/2)", None),
    ("LN(x^2*y^2)", "2*LN(ABS(x*y))", None),
    ("LN((x/y)^2)", "2*LN(ABS(x/y))", None),
    ("LN((x/y)^2)", "2*LN(x/ABS(y))", POSITIVE_X),
    ("LN(1/(x^2*y^2))", "-2*LN(ABS(x*y))", None),
    ("LN(x^4*y^2)", "2*LN(x^2*ABS(y))", None),
    ("LN(8*x^3)", "LN(8*x^3)", None),
    ("LN(8*x^3)", "3*LN(2*x)", POSITIVE_X),
    ("LN(2*x^2)", "LN(2*x^2)", None),
    ("LN(x^2*y)", "LN(x^2*y)", None),
    ("LN(x^2 + 2*x + 1)", "2*LN(ABS(x + 1))", None),
    ("LN(x^4 + 2*x^2 + 1)", "2*LN(x^2 + 1)", None),
    ("LN(x^2 - 1)", "LN(x^2 - 1)", None),
    ("LN(4*x^2)", "LN(4*x^2)", COMPLEX_X),
    # A complex `x^2 + 2*x + 1` is not taken out of the logarithm, but its argument is
    # factored to show the repeated factor.
    ("LN(x^2 + 2*x + 1)", "LN((x + 1)^2)", COMPLEX_X),
    # A sum of quotients is written over one denominator, as LIN_FRAC's substitutions
    # and the integral of a logarithm of a quotient leave it.
    ("LN((y - 2)/(x + 1) + 1)", "LN((x + y - 1)/(x + 1))", None),
    ("LN(d/b + (c - a*d/b)/(b*x + a))", "LN((d*x + c)/(b*x + a))", None),
    ("LN(SQRT((y - 2)/(x + 1) - 1))", "LN(-(x - y + 3)/(x + 1))/2", None),
    ("LN(x + 1/x)", "LN(x + 1/x)", None),
    ("LN(1/x)", "LN(1/x)", None),
    ("LN(x^(-2))", "LN(1/x^2)", COMPLEX_X),
    # A real power of `#e` is a positive factor, so it leaves the logarithm, following
    # the original. The rest of the argument stays whole, also beside a term in its
    # variable.
    ("LN(2*x^3*EXP(x))", "LN(2*x^3) + x", None),
    ("LN(x/EXP(y))", "LN(x) - y", None),
    ("LN(2*EXP(x))", "x + LN(2)", None),
    ("LN(4*x^2*EXP(x))", "2*LN(2*ABS(x)) + x", None),
    ("LN(x*EXP(x))", "LN(x*#e^x)", COMPLEX_X),
    ("LN(x*EXP(#i*y))", "LN(ABS(x)) + #i*ATAN(x*SIN(y), x*COS(y))", None),
    ("LN(2*x) + x", "LN(2*x) + x", None),
    ("LN(x*y)", "LN(x*y)", Context(logarithm=Direction.EXPAND)),
    (
        "LN(x*y)",
        "LN(x) + LN(y)",
        declared(
            "x :epsilon Real (0, inf)",
            "y :epsilon Real (0, inf)",
            logarithm=Direction.EXPAND,
        ),
    ),
    (
        "LN(x) + LN(y)",
        "LN(x*y)",
        declared(
            "x :epsilon Real (0, inf)",
            "y :epsilon Real (0, inf)",
            logarithm=Direction.COLLECT,
        ),
    ),
    ("LN(x) + LN(y)", "LN(x) + LN(y)", Context(logarithm=Direction.COLLECT)),
    ("#e^(x + y)", "#e^x*#e^y", Context(exponential=Direction.EXPAND)),
    ("#e^x*#e^y", "#e^(x + y)", Context(exponential=Direction.COLLECT)),
    # Powers of one base also collect in Auto, not because it's shorter: sympy's
    # `n*x^n/x` for `DIF(x^n, x)` is the same length, but the original never writes
    # that form.
    ("x^n/x", "x^(n - 1)", None),
    ("DIF(x^n, x)", "n*x^(n - 1)", None),
    # `a^LN(b)` equals `b^LN(a)` (both are `#e^(LN(a)*LN(b))`), and is written with
    # the smaller base.
    ("2^LN(3) - 3^LN(2)", "0", None),
    ("2^LN(5) - 5^LN(2)", "0", None),
    ("3^LN(2)", "2^LN(3)", None),
    ("#e^(LN(2)*LN(3))", "2^LN(3)", None),
    ("5^LN(2)/2^LN(5)", "1", None),
    ("x^LN(2)", "x^LN(2)", None),
    # Expand splits an even power of a real argument too, also inside a product. An
    # odd power and a complex argument stay.
    ("LN(x^2)", "2*LN(ABS(x))", Context(logarithm=Direction.EXPAND)),
    ("LN(4*x^2)", "2*LN(ABS(x)) + 2*LN(2)", Context(logarithm=Direction.EXPAND)),
    ("LN(x^3)", "LN(x^3)", Context(logarithm=Direction.EXPAND)),
    (
        "LN(z^2)",
        "LN(z^2)",
        declared("z :epsilon Complex", logarithm=Direction.EXPAND),
    ),
]


@pytest.mark.parametrize(("text", "expected", "context"), LOGARITHMS, ids=str)
def test_logarithms_and_exponentials(text, expected, context):
    assert simp(text, context) == expected


def test_a_line_through_logarithms_stays_a_line_when_approximated():
    """CURV_FIT.MTH fits a line to the logarithms of data. Combined by the power rule,
    the line was `LN(2.93615*16^(0.142857*x)*...)`, and on its six data points the fit
    ran away."""
    approximate = Context().with_precision(Precision.APPROXIMATE)
    assert simp("LN(3)*x + LN(5)", approximate) == "1.098612288*x + 1.609437912"
    fitted = "FIT([x, a*x + b], [[1, LN(1.5)], [2, LN(0.8)], [3, LN(0.4)]])"
    assert simp(fitted, approximate) == "1.077099448 - 0.6608779199*x"


def test_a_long_rational_coefficient_of_a_logarithm_stays_outside():
    """The power rule is for small rationals: a long one, as approximation leaves it,
    would take sympy minutes to raise a number to."""
    approximate = Context().with_precision(Precision.APPROXIMATE)
    k = "12345678901/98765432109"
    assert simp(f"(LN(0.65) + 0.5772156649)*{k}", approximate) == "0.01830409343"
    assert simp(f"LN(2)*{k} + LN(3)") == "LN(3) + 12345678901*LN(2)/98765432109"


# -- the branch setting -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected", "branch"),
    [
        # Derive gives the principal cube root in rectangular form,
        # `1 + SQRT(3)*#i`, and approximates it as `1 + 1.73205*#i`.
        ("(-8)^(1/3)", "1 + SQRT(3)*#i", Branch.PRINCIPAL),
        ("(-8)^(1/3)", "-2", Branch.REAL),
        ("SQRT(x^2)", "ABS(x)", Branch.PRINCIPAL),
        # Any permits the rewrite without a domain proof.
        ("SQRT(x^2)", "x", Branch.ANY),
        ("SQRT(x^2 - 2*x + 1)", "ABS(x - 1)", Branch.PRINCIPAL),
        # Confirmed in Derive 4.11.
        ("SQRT(x^2 - 2*x + 1)", "x - 1", Branch.ANY),
        ("SQRT(8/(2*SIN(x)^2))", "2/ABS(SIN(x))", Branch.PRINCIPAL),
        ("SQRT(8/(2*SIN(x)^2))", "2/SIN(x)", Branch.ANY),
        # A power with a multiple exponent stays one power, not the power of an
        # absolute value.
        ("(x - r)^(2*k)", "(x - r)^(2*k)", Branch.ANY),
        ("x^(-2*k)", "x^(-2*k)", Branch.ANY),
        ("SQRT(x)*SQRT(y)", "SQRT(x*y)", Branch.ANY),
    ],
    ids=str,
)
def test_which_root_an_expression_may_mean(text, expected, branch):
    assert simp(text, Context(branch=branch)) == expected


def test_any_branch_substitutes_into_a_root_whatever_the_sign():
    # ODE.MTH's HOMOGENEOUS_2 substitutes `y*x^2` for `y` in `-x*(x + SQRT(y))/y`.
    text = "LIM(-x*(x + SQRT(y))/y, y, y*x^2)"
    assert simp(text, Context(branch=Branch.ANY)) == "-(SQRT(y) + 1)/y"


def test_any_branch_introduces_no_absolute_value_in_a_logarithm():
    # ODE.MTH's FUNCTIONAL integrates this for `y' - TAN(x - y + 1) - 1`; Derive gives
    # `-LN(COT(t))`.
    context = Context(branch=Branch.ANY)
    assert simp("INT((TAN(t)^2 + 1)/TAN(t), t)", context) == "LN(TAN(t))"
    assert simp("#e^(-INT((TAN(t)^2 + 1)/TAN(t), t))", context) == "COT(t)"
    assert simp("LN(x^2)", context) == "2*LN(x)"
    assert simp("LN(x^2)") == "2*LN(ABS(x))"


def test_any_branch_takes_the_root_of_a_perfect_square_in_a_call():
    # ODE.MTH's SPECIAL_A_1 takes this root, of `q^2 - 4*r` for a declared PHI(x).
    text = "SQRT(4*F(x)^2 - 8*k*F(x) + 4*k^2)"
    context = Context(branch=Branch.ANY)
    assert simp(text, context, declaring("F")) == "2*k - 2*F(x)"


#: `#e^(u*LN(b))` is `b^u`, following the original: term by term through a sum in the
#: exponent, with the terms that have no logarithm left over `#e`. Of two logarithms in a
#: term, the one whose argument has the most main variable gives the base. The
#: exponential stays under Exponential Collect.
POWERS_OF_LOGARITHMS = [
    ("#e^(3*x*LN(y))", "y^(3*x)", None),
    ("#e^(x*LN(2))", "2^x", None),
    ("#e^(x*LN(y + 1))", "(y + 1)^x", None),
    ("#e^(-x*LN(y)/2)", "y^(-x/2)", None),
    ("#e^(#i*x*LN(y))", "y^(#i*x)", None),
    ("#e^(3*x*LN(y) + 2)", "#e^2*y^(3*x)", None),
    ("#e^(x + x*LN(y))", "y^x*#e^x", None),
    ("#e^(x*LN(y) + x*LN(z))", "y^x*z^x", None),
    ("#e^(x*(LN(y) + LN(z)))", "y^x*z^x", None),
    ("#e^(x*y*LN(z) + 3*LN(w))", "w^3*z^(x*y)", None),
    ("#e^(LN(x)*LN(y))", "x^LN(y)", None),
    ("#e^(LN(y)*LN(x))", "x^LN(y)", None),
    ("#e^(LN(x)*LN(y))", "y^LN(x)", Context(order=("y", "x", "z"))),
    ("#e^(2*LN(x)*LN(y))", "x^(2*LN(y))", None),
    ("#e^(x*LN(y)*LN(z))", "y^(x*LN(z))", None),
    ("#e^(x*LN(y)*LN(2))", "y^(LN(2)*x)", None),
    ("#e^(LN(x + 1)*LN(y))", "(x + 1)^LN(y)", None),
    ("#e^(LN(z)*LN(y + 1))", "(y + 1)^LN(z)", None),
    ("#e^(LN(x*y)*LN(z))", "(x*y)^LN(z)", None),
    ("#e^(LN(y)^2)", "#e^(LN(y)^2)", None),
    # A complex number in the exponent stays there, following the original.
    ("#e^(#i*LN(2))", "#e^(#i*LN(2))", None),
    ("#e^(-pi/2 + #i*LN(2))", "#e^(-pi/2 + #i*LN(2))", None),
    ("#e^(pi*LN(2))", "2^pi", None),
    ("SINH(x*LN(y))", "y^x/2 - y^(-x)/2", None),
    ("#e^(3*x*LN(y))", "y^(3*x)", Context(exponential=Direction.EXPAND)),
    ("#e^(3*x*LN(y))", "#e^(3*x*LN(y))", Context(exponential=Direction.COLLECT)),
    (
        "#e^(3*x*LN(y) + 2)",
        "#e^(3*x*LN(y) + 2)",
        Context(exponential=Direction.COLLECT),
    ),
]


@pytest.mark.parametrize(
    ("text", "expected", "context"), POWERS_OF_LOGARITHMS, ids=str
)
def test_an_exponential_of_a_logarithm_is_a_power(text, expected, context):
    assert simp(text, context) == expected


#: Logarithms of numbers keep a rational argument: fractional coefficients are joined
#: over their common denominator, and a root comes out of a logarithm. Whole
#: coefficients are powers of the arguments, and a lone logarithm stands.
LOGARITHMS_OF_NUMBERS = [
    ("LN(7)/2 - LN(5)/2", "LN(7/5)/2"),
    ("LN(2)/2 + LN(7)/2 - LN(3)/2 - LN(5)/2", "LN(14/15)/2"),
    ("LN(2)/4 + LN(3)/4 - LN(7)/4", "LN(6/7)/4"),
    ("LN(3)/6 - LN(2)/3", "LN(3/4)/6"),
    ("LN(7)/2 + LN(2)", "LN(28)/2"),
    ("LN(2)/2 - LN(3)/2 + pi", "pi + LN(2/3)/2"),
    ("LN(2)/2 + LN(3)/2 + LN(x + 1)", "LN(x + 1) + LN(6)/2"),
    ("LN(2)/2 + LN(8)/2 + x", "x + 2*LN(2)"),
    ("LN(SQRT(210)/15)", "LN(14/15)/2"),
    ("LN((14/15)^(1/3))", "LN(14/15)/3"),
    ("LN((6/7)^(1/4))", "LN(6/7)/4"),
    ("LN(2*SQRT(7))", "LN(28)/2"),
    ("LN(1/SQRT(2))", "-LN(2)/2"),
    ("LN(2^(1/3)*SQRT(3))", "LN(108)/6"),
    ("INT(1/(1 - x^2), x, 5, 6)", "LN(14/15)/2"),
    ("INT(1/(4 - x^2), x, 5, 6)", "LN(6/7)/4"),
    ("3*LN(2) + LN(5)", "LN(40)"),
    ("LN(2)/2 + x", "x + LN(2)/2"),
    ("LN(SQRT(2) + 1)", "LN(SQRT(2) + 1)"),
]


@pytest.mark.parametrize(("text", "expected"), LOGARITHMS_OF_NUMBERS, ids=str)
def test_a_logarithm_of_a_number_keeps_a_rational_argument(text, expected):
    assert simp(text) == expected


_COLLECT = Context(logarithm=Direction.COLLECT)
_EXPAND = Context(logarithm=Direction.EXPAND)

#: Sums of logarithms in normal form (see `logarithms.LogView`): every
#: positive factor split out of its argument, the coefficients of one base collected, a
#: conjugate counted as the reciprocal of its partner, and the positive bases joined
#: again into a logarithm whose coefficient they are whole multiples of. One case per
#: mechanism and direction, and the inputs that took Simplify more than one pass before.
LOGARITHM_SUMS = [
    # Conjugate arguments have opposite phases except on the negative real axis.
    # At x = -1, y = 0 both principal logarithms contribute #i*pi.
    ("LN(x+#i) + LN(x-#i)", "LN(x^2 + 1)", None),
    (
        "LN(x+#i*y) + LN(x-#i*y)",
        "LN(x^2 + y^2) + #i*(ATAN(-y, x) + ATAN(y, x))",
        None,
    ),
    ("LN(x^2+#i*y) + LN(x^2-#i*y)", "LN(x^4 + y^2)", None),
    ("LN(x^2+#i/y) + LN(x^2-#i/y)", "LN(x^4 + 1/y^2)", None),
    ("LN(2+#i) + LN(2-#i)", "LN(5)", None),
    ("LN(#i*(x+1)) + LN(-#i*(x+1))", "2*LN(ABS(x + 1))", _COLLECT),
    (
        "LN(x+2*#i*(y^2+1)) + LN(x-2*#i*(y^2+1))",
        "LN(x^2 + 4*(y^2 + 1)^2)",
        None,
    ),
    ("LN(x+#i) + LN(x-#i)", "LN(x - #i) + LN(x + #i)", COMPLEX_X),
    ("LN(x+#i) - LN(x-#i)", "#i*(pi - 2*ATAN(x))", None),
    ("2*LN(x+2*#i) + 2*LN(x-2*#i) - LN(x^2+4)", "LN(x^2 + 4)", None),
    # Only the log of the modulus participates in collection.
    ("LN(2+#i) + LN(3)", "LN(45)/2 + #i*ATAN(1/2)", None),
    ("LN(2+#i)/2", "LN(5)/4 + #i*ATAN(1/2)/2", _COLLECT),
    ("LN(x+#i)/2", "LN(x^2 + 1)/4 + #i*(pi - 2*ATAN(x))/4", _COLLECT),
    (
        "a*(b*LN(y+#i)+c)+a*b*LN(x)",
        "a*(b*(2*LN(x) + LN(y^2 + 1)) + 2*c)/2 + #i*a*b*(pi - 2*ATAN(y))/2",
        None,
    ),
    # Collect coefficients before joining. The two logs first meet
    # in the constant term or in the coefficient of x.
    ("(x+1)*LN(2)-x*LN(2)+LN(3)", "LN(6)", None),
    ("(x+1)*LN(2)+x*LN(3)", "LN(6)*x + LN(2)", None),
    ("(x+y)*LN(3)+(x-y)*LN(2)", "LN(6)*x + LN(3/2)*y", None),
    ("x*LN(2)+(y+1)^5*LN(3)", "LN(2)*x + LN(3)*(y + 1)^5", None),
    ("(x+1)^3*LN(2)+(x+1)^2*LN(3)", "(LN(2)*x + LN(6))*(x + 1)^2", None),
    # A positive factor comes out; a whole multiple goes back in, a fraction stays out,
    # and one argument takes it to the lowest power, the one of highest degree first.
    ("LN(x^2 + 1) - LN(x)", "-LN(x/(x^2 + 1))", None),
    ("2*LN(x^2 + 1) - LN(x)", "-LN(x/(x^2 + 1)^2)", None),
    ("2*LN(x) - LN(x^2 + 1)", "2*LN(x) - LN(x^2 + 1)", None),
    ("LN(x*(q^2 + 1)) + LN(q^2 + 1)/2", "LN(x) + 3*LN(q^2 + 1)/2", None),
    ("LN(2*x*SQRT(q^2 + 1))", "LN(2*x) + LN(q^2 + 1)/2", None),
    ("LN(x)/2 + LN(y^2 + 1)", "LN(x*(y^2 + 1)^2)/2", None),
    ("LN(q^2 + 1)/2 + LN(q^2 + 2)/2", "LN((q^2 + 1)*(q^2 + 2))/2", None),
    (
        "LN(x + 1) + LN(x^3 + 1) + LN(x^2 + 1)",
        "LN((x^2 + 1)*(x^2 - x + 1)) + 2*LN(x + 1)",
        None,
    ),
    ("LN(x + 1) - LN(x - 1)", "LN(x + 1) - LN(x - 1)", None),
    ("LN(x*y^2 + x)", "LN(x*(y^2 + 1))", None),
    ("LN(x^2 - x) - LN(x)", "LN(x^2 - x) - LN(x)", None),
    ("x*LN(2*x) + x*LN(SQRT(q^2 + 1) - q)", "x*LN(2*x*(SQRT(q^2 + 1) - q))", None),
    # A rational scale raised to a whole power stays factored in the logarithm of a sum.
    ("3/2*LN(9) - LN(x)", "-LN(x/27)", None),
    ("LN(x + 1) + LN(6)/2", "LN(x + 1) + LN(6)/2", None),
    ("LN(x + 1) - LN(2)", "LN((x + 1)/2)", None),
    ("LN(x/2 + 1/2)", "LN((x + 1)/2)", None),
    ("LN(x + 1) + LN(2)", "LN(2*(x + 1))", None),
    ("LN(x + 1) - LN(1000)", "LN((x + 1)/1000)", None),
    ("LN(x + 1) - LN(1001)", "LN(x + 1) - LN(1001)", None),
    ("LN(8/(SQRT(q^2 + 4) + q)^(5/2))", "3*LN(2) - 5*LN(SQRT(q^2 + 4) + q)/2", None),
    ("LN((4/(9*(x - 2)))^2) - LN(x)", "2*LN(4/(9*ABS(x - 2))) - LN(x)", None),
    # A power of an argument of unknown sign is one entry with its absolute value.
    ("LN(x^2) + 2*LN(q^2 + 1)", "2*LN((q^2 + 1)*ABS(x))", None),
    ("LN(2*x^2)", "LN(2*x^2)", None),
    ("LN(x^6) - 6*LN(ABS(x))", "0", None),
    # The product with the conjugate is x^2, which can vanish.
    ("LN(SQRT(x^2 + 1) - 1)", "LN(SQRT(x^2 + 1) - 1)", None),
    # Conjugates multiplying to 1, to a number and to a polynomial.
    ("LN(SQRT(q^2 + 1) + q) + LN(SQRT(q^2 + 1) - q)", "0", None),
    ("LN(SQRT(q^2 + 1) + q) - LN(SQRT(q^2 + 1) - q)", "2*LN(SQRT(q^2 + 1) + q)", None),
    ("-LN(SQRT(q^2 + 1) - q)", "LN(SQRT(q^2 + 1) + q)", None),
    ("LN(SQRT(q^2 + 4) + q) + LN(SQRT(q^2 + 4) - q)", "2*LN(2)", None),
    (
        "LN(x*(SQRT(q^2 + 2) + 1)) - LN(SQRT(q^2 + 2) - 1)",
        "LN(x*(SQRT(q^2 + 2) + 1)/(SQRT(q^2 + 2) - 1))",
        None,
    ),
    ("LN(x*(SQRT(q^2 + 1) + q)) + LN(SQRT(q^2 + 1) - q)", "LN(x)", None),
    ("SIN(LN(x*(SQRT(q^2 + 1) + q)) + LN(SQRT(q^2 + 1) - q))", "SIN(LN(x))", None),
    ("LN(x*(SQRT(q^2 + 1) + q)) + LN(y*(SQRT(q^2 + 1) - q))", "LN(x) + LN(y)", None),
    ("LN(x/(SQRT(q^2 + 1) - q))", "LN(x*(SQRT(q^2 + 1) + q))", None),
    (
        "LN(-x*(SQRT(q^2 + 1) + q)) + 2*LN(SQRT(q^2 + 1) - q)",
        "LN(-x*(SQRT(q^2 + 1) - q))",
        None,
    ),
    (
        "LN(SQRT(q^2 + 1) + q) - LN(SQRT(q^2 + 4) - q)",
        "LN((SQRT(q^2 + 1) + q)*(SQRT(q^2 + 4) + q)/4)",
        None,
    ),
    (
        "-LN((SQRT(q^2 + 2) + 1)/(q^2 + 1)^2)/3",
        "LN((SQRT(q^2 + 2) - 1)*(q^2 + 1))/3",
        None,
    ),
    # Once more than one pass.
    ("LN(3*SQRT(q^2 + 3) - 3*q)/2 + LN(q + SQRT(q^2 + 3))/2 - LN(x)", "-LN(x/3)", None),
    (
        "-LN(SIN(x)*(SQRT(q^2 + 4) + q)*(q + SQRT(q^2 + 3))) + 3/2*LN(SQRT(q^2 + 4) - q)"
        " + 2*LN(3*SQRT(q^2 + 3) - 3*q) - LN(x)",
        "-LN(x*(SQRT(q^2 + 3) + q)^3/648) - LN(SIN(x)) - 5*LN(SQRT(q^2 + 4) + q)/2",
        None,
    ),
    (
        "2*LN(2*q^2 + 2/(SQRT(5) + 2)) - LN(SIN(x))",
        "-LN(SIN(x)/(4*(q^2 + SQRT(5) - 2)^2))",
        None,
    ),
    # A logarithm's argument is written alike wherever it stands: beside `a`, the sum
    # sees the joined logarithm as one sealed kernel and does not multiply out its
    # argument, from which the next split would take a different factor out.
    ("a + LN(t^2 - 4) + LN(a^2 + 1)", "LN((a^2 + 1)*(t^2 - 4)) + a", None),
    # Splitting LN(COS(t)*#e^a) contributes to both the LN(COS(t)) row
    # and the ordinary terms. Both receive the coefficient 3.
    (
        "3*LN(COS(t)*#e^a) + 3*LN(a^2 + 1) + LN(t)",
        "3*LN((a^2 + 1)*COS(t)) + LN(t) + 3*a",
        None,
    ),
    # Collect joins fractions in as roots, also of numbers; Expand joins nothing.
    ("LN(x)/2 + LN(y^2 + 1)", "LN(SQRT(x)*(y^2 + 1))", _COLLECT),
    ("LN(x)/(LN(y)/2 + LN(2)/3)", "2*LN(x)/LN(2^(2/3)*y)", _COLLECT),
    ("LN(x^2 + 1) - LN(x)", "-LN(x/(x^2 + 1))", _COLLECT),
    ("3/2*LN(9) - LN(x)", "-LN(x/27)", _COLLECT),
    ("LN(x*(SQRT(q^2 + 1) + q))/2 + LN(SQRT(q^2 + 1) - q)/2", "LN(SQRT(x))", _COLLECT),
    (
        "LN(x*(SQRT(q^2 + 1) + q)) + LN(SQRT(q^2 + 1) - q)/2",
        "LN(x) + LN(SQRT(q^2 + 1) + q)/2",
        _EXPAND,
    ),
    ("3/2*LN(9) - LN(x)", "3*LN(3) - LN(x)", _EXPAND),
    ("LN(x*y^2 + x)", "LN(x) + LN(y^2 + 1)", _EXPAND),
]


def _same_values(given: str, answer: str, context: Context) -> None:
    """That `given` and `answer` agree at points where every variable is sampled at a
    negative and a positive value, as `LN(x)` is complex for a negative `x` and an
    identity must hold there too."""
    given, answer = (to_sympy(parse(side), context) for side in (given, answer))
    symbols = sorted(given.free_symbols | answer.free_symbols, key=str)
    samples = (sp.Rational(-7, 5), sp.Rational(3, 2))
    for values in itertools.product(samples, repeat=len(symbols)):
        point = dict(zip(symbols, values))
        difference = complex((given - answer).xreplace(point).evalf(30))
        assert abs(difference) < 1e-20, point


@pytest.mark.parametrize(
    ("text", "expected", "context"),
    LOGARITHM_SUMS,
    ids=[
        f"{text}-{c.logarithm.value if c else 'Auto'}" for text, _, c in LOGARITHM_SUMS
    ],
)
def test_a_sum_of_logarithms_is_written_in_normal_form(text, expected, context):
    """The answer, that it is a fixed point, and its value: the rules rewrite values,
    so an expectation copied from a wrong answer would still fail."""
    context = context or Context()
    assert simp(text, context) == expected
    assert simp(expected, context) == expected
    _same_values(text, expected, context)


#: Writings of one sum of logarithms, each a chain of the answers successive Simplifies
#: gave when the rules took it apart and joined it locally, one form at a time.
ONE_SUM_WRITTEN_SEVERAL_WAYS = [
    (["3/2*LN(9) - LN(x)", "3*LN(3) - LN(x)", "-LN(x/27)"], None),
    (["-LN(x) + LN(x*y) + 3/2*LN(9)", "-LN(x) + LN(x*y) + 3*LN(3)"], None),
    (
        [
            "LN(3*SQRT(q^2 + 3) - 3*q)/2 + LN(q + SQRT(q^2 + 3))/2 - LN(x)",
            "LN(3) - LN(x)",
            "-LN(x/3)",
        ],
        None,
    ),
    (
        [
            "LN((q + SQRT(q^2 + 3))^2*x*y) + 3/2*LN(3*SQRT(q^2 + 3) - 3*q)"
            " + 3/2*LN(q + SQRT(q^2 + 3)) - LN(x)",
            "-LN(x) + LN(x*y*(SQRT(q^2 + 3) + q)^2) + 3*LN(3)",
            "LN(x*y*(SQRT(q^2 + 3) + q)^2) - LN(x/27)",
        ],
        None,
    ),
    (
        [
            "-LN(SIN(x)*(SQRT(q^2 + 4) + q)*(q + SQRT(q^2 + 3)))"
            " + 3/2*LN(SQRT(q^2 + 4) - q) + 2*LN(3*SQRT(q^2 + 3) - 3*q) - LN(x)",
            "-LN(x*(SQRT(q^2 + 3) + q)^2/81)"
            " - LN((SQRT(q^2 + 3) + q)*(SQRT(q^2 + 4) + q)*SIN(x))"
            " + 3*LN(SQRT(q^2 + 4) - q)/2",
            "-LN(x*(SQRT(q^2 + 3) + q)^3/81) - LN(SIN(x))"
            " + LN(8/(SQRT(q^2 + 4) + q)^(5/2))",
            "-LN(x*(SQRT(q^2 + 4) + q)^(5/2)*(SQRT(q^2 + 3) + q)^3/648) - LN(SIN(x))",
        ],
        None,
    ),
    (["LN(x*y^2 + x)", "LN(x*(y^2 + 1))", "LN(x) + LN(y^2 + 1)"], _EXPAND),
]


@pytest.mark.parametrize(
    ("writings", "context"), ONE_SUM_WRITTEN_SEVERAL_WAYS, ids=lambda case: str(case)[:60]
)
def test_one_sum_of_logarithms_has_one_answer_however_written(writings, context):
    """The answer is a function of what the logarithms add up to, so every writing of
    one sum lands on one text."""
    assert len({simp(text, context or Context()) for text in writings}) == 1


def test_a_sum_of_logarithms_beyond_the_bounds_is_joined_without_search():
    """Among more than `_CONJUGATE_LOGARITHMS` candidates conjugates are not sought,
    though the one argument the positive bases are joined into, finished, multiplies
    them out; and a sum of logarithms of large positive polynomials is joined without
    factoring or multiplying out anything: with 24 of them, at once."""
    pair = ["LN(SQRT(q^2 + 4) + q)", "LN(SQRT(q^2 + 4) - q)"]
    assert simp(" + ".join(pair)) == "2*LN(2)"
    roots = [f"LN(SQRT(q^2 + {k}) + q)" for k in range(5, 12)]
    joined = "*".join(f"(SQRT(q^2 + {k}) + q)" for k in range(5, 12))
    assert simp(" + ".join(pair + roots)) == f"LN(4*{joined})"
    large = " + ".join(f"LN((a^2 + b^2 + c^2 + {k})^3)" for k in range(1, 25))
    start = time.perf_counter()
    assert simp(large).startswith("3*LN((a^2 + b^2 + c^2 + 1)*")
    assert time.perf_counter() - start < 2


#: Three cases stay as powers. The base can be symbolic, a fifth root would
#: need nested radicals, and a seventh root would need a cosine, bringing
#: back the polar form the rule avoids.
RECTANGULAR = [
    ("(1 + #i)^3", "-2 + 2*#i"),
    ("(-8)^(2/3)", "-2 + 2*SQRT(3)*#i"),
    ("(-1)^(1/4)", "SQRT(2)/2 + SQRT(2)*#i/2"),
    ("(-x)^(1/3)", "(-x)^(1/3)"),
    ("(-32)^(1/5)", "2*(-1)^(1/5)"),
    ("(-1)^(1/7)", "(-1)^(1/7)"),
]


@pytest.mark.parametrize(("text", "expected"), RECTANGULAR, ids=str)
def test_a_numeric_power_that_is_complex_is_written_in_rectangular_form(text, expected):
    assert simp(text) == expected


#: Powers multiplied together are one number, with the product of their moduli and the
#: sum of their angles: two eighths of a turn make a quarter, plainly written though
#: neither factor is. The last two add up to angles that are not, and stand.
RECTANGULAR_PRODUCTS = [
    ("(-1)^(1/8)*SQRT(1 + #i)", "2^(3/4)/2 + 2^(3/4)*#i/2"),
    ("(-1)^(1/8)/2^(3/4)*SQRT(1 + #i) + #i*#e^(pi*#i/2)", "-1/2 + #i/2"),
    ("SQRT(1 + #i)*SQRT(1 - #i)", "SQRT(2)"),
    ("SQRT(1 + #i)/(-1)^(1/8)", "2^(1/4)"),
    ("(-1)^(1/8)/SQRT(1 + #i)", "2^(3/4)/2"),
    ("SQRT(-1 + #i)*(-1)^(1/8)", "2^(1/4)*#i"),
    ("SQRT(-1 - #i)*(-1)^(1/8)", "2^(3/4)/2 - 2^(3/4)*#i/2"),
    ("SQRT(2 + 2*#i)*SQRT(1 + #i)", "SQRT(2) + SQRT(2)*#i"),
    ("(1 + SQRT(3)*#i)^(1/4)*(-1)^(1/6)", "2^(3/4)/2 + 2^(3/4)*#i/2"),
    ("#e^(#i*pi/8)*SQRT(1 - #i)", "2^(1/4)"),
    ("x*pi*SQRT(1 + #i)*SQRT(1 - #i)", "SQRT(2)*pi*x"),
    ("(-1)^(1/8)*(-1)^(1/5)*SQRT(1 + #i)", "(-1)^(13/40)*SQRT(1 + #i)"),
    ("(-1)^(1/8)*(-1)^(1/7)*SQRT(1 + #i)", "(-1)^(15/56)*SQRT(1 + #i)"),
]


#: A power that is not plainly written still has real radicals for its parts, and they
#: are used where one part cancels: in a term added to its conjugate or taken from it,
#: and in a product. The first two are Derive 6's answers. Where the parts don't cancel,
#: a square root is in rectangular form anyway (see `RECTANGULAR_ROOTS`), and the terms
#: are collected; a seventh of a turn has no radicals and stands.
CANCELLED_PARTS = [
    ("SQRT(1 + #i) + SQRT(1 - #i)", "SQRT(2)*SQRT(SQRT(2) + 1)"),
    ("SQRT(1 + #i) - SQRT(1 - #i)", "SQRT(2)*#i*SQRT(SQRT(2) - 1)"),
    ("SQRT(1 - #i) - SQRT(1 + #i)", "-SQRT(2)*#i*SQRT(SQRT(2) - 1)"),
    ("#i*SQRT(1 + #i) - #i*SQRT(1 - #i)", "-SQRT(2)*SQRT(SQRT(2) - 1)"),
    ("SQRT(-1 + #i) + SQRT(-1 - #i)", "SQRT(2)*SQRT(SQRT(2) - 1)"),
    ("SQRT(1 + 2*#i) + SQRT(1 - 2*#i)", "SQRT(2)*SQRT(SQRT(5) + 1)"),
    ("SQRT(1/2 + #i/3) - SQRT(1/2 - #i/3)", "SQRT(3)*#i*SQRT(SQRT(13) - 3)/3"),
    ("1/SQRT(1 + #i) + 1/SQRT(1 - #i)", "SQRT(SQRT(2) + 1)"),
    ("1/SQRT(1 + 2*#i) + 1/SQRT(1 - 2*#i)", "SQRT(10)*SQRT(SQRT(5) + 1)/5"),
    ("3*x*SQRT(1 + #i) + 3*x*SQRT(1 - #i)", "3*SQRT(2)*SQRT(SQRT(2) + 1)*x"),
    (
        "SQRT(1 + #i) + SQRT(1 - #i) + SQRT(2 + #i) + SQRT(2 - #i)",
        "SQRT(2)*SQRT(SQRT(5) + 2) + SQRT(2)*SQRT(SQRT(2) + 1)",
    ),
    ("(-1)^(1/8) + (-1)^(-1/8)", "SQRT(SQRT(2) + 2)"),
    ("#e^(#i*pi/8) + #e^(-#i*pi/8)", "SQRT(SQRT(2) + 2)"),
    ("(-1)^(1/10) + (-1)^(-1/10)", "SQRT(2)*SQRT(SQRT(5) + 5)/2"),
    ("(-1)^(1/5) + (-1)^(-1/5)", "SQRT(5)/2 + 1/2"),
    ("SQRT(1 + 2*#i)*SQRT(1 - 2*#i)", "SQRT(5)"),
    ("u^2049*SQRT(1 + 2*#i)*SQRT(1 - 2*#i)", "SQRT(5)*u^2049"),
    ("(1 + 2*#i)^(3/2)*(1 - 2*#i)^(3/2)", "5*SQRT(5)"),
    (
        "SQRT(1 + #i) + 2*SQRT(1 - #i)",
        "3*SQRT(2)*SQRT(SQRT(2) + 1)/2 - SQRT(2)*#i*SQRT(SQRT(2) - 1)/2",
    ),
    (
        "(1 + 2*#i)^(3/2) + (1 - 2*#i)^(3/2)",
        "-SQRT(2)*SQRT(5*SQRT(5) - 11)",
    ),
    ("(-1)^(1/7) + (-1)^(-1/7)", "(-1)^(1/7) - (-1)^(6/7)"),
    ("SQRT(x + #i) + SQRT(x - #i)", "SQRT(2)*SQRT(SQRT(x^2 + 1) + x)"),
]


@pytest.mark.parametrize(("text", "expected"), CANCELLED_PARTS, ids=str)
def test_complex_powers_are_real_radicals_where_a_part_cancels(text, expected):
    assert simp(text) == expected


#: A square root of `a + b*#i` is `SQRT((r + a)/2) + #i*SIGN(b)*SQRT((r - a)/2)`, with
#: `r = SQRT(a^2 + b^2)`. Derive 6 simplifies `SQRT(1 + 2*#i)` to `SQRT(2*SQRT(5) +
#: 2)/2 + #i*SQRT(2*SQRT(5) - 2)/2`, and so with parts that are roots of rationals, and
#: other half-integer powers. Beside another complex power that stays, a root stays
#: too: the product is polar form anyway.
#:
#: Derive 6 simplifies `SQRT(a + b*#i)` to `SQRT(2)*SQRT(SQRT(a^2 + b^2) + a)/2 +
#: SQRT(2)*#i*SQRT(SQRT(a^2 + b^2) - a)*SIGN(b)/2` for any `a` and `b`. That is wrong at
#: `b = 0` for a negative `a`, where `SIGN(b)` is 0: `SQRT(-4)` is `2*#i`, and the
#: formula gives 0. So here the form is taken only where it holds for every value: `b`
#: proved nonzero, with its sign where that is known, or `a` proved nonnegative. A `b`
#: proved nonnegative also takes the form with no `SIGN`: where it is 0 the form gives
#: `#i*SQRT(-a)` for a negative `a`, which is right; a `b` proved nonpositive doesn't,
#: as `-#i*SQRT(-a)` would be wrong there. A part that isn't plainly real, as `LN(x)`
#: isn't, leaves the root as it is.
RECTANGULAR_ROOTS = [
    (
        "SQRT(1+#i)+x*(-1)^(13/40)*SQRT(1+#i)",
        "(-1)^(13/40)*SQRT(1 + #i)*x + SQRT(2)*SQRT(SQRT(2) + 1)/2"
        " + SQRT(2)*#i*SQRT(SQRT(2) - 1)/2",
        None,
    ),
    (
        "SQRT(1 + 2*#i)",
        "SQRT(2)*SQRT(SQRT(5) + 1)/2 + SQRT(2)*#i*SQRT(SQRT(5) - 1)/2",
        None,
    ),
    ("SQRT(3 + 4*#i)", "2 + #i", None),
    (
        "SQRT(1 - SQRT(2)*#i)",
        "SQRT(2)*SQRT(SQRT(3) + 1)/2 - SQRT(2)*#i*SQRT(SQRT(3) - 1)/2",
        None,
    ),
    (
        "SQRT(SQRT(2) + #i)",
        "SQRT(2)*SQRT(SQRT(3) + SQRT(2))/2 + SQRT(2)*#i*SQRT(SQRT(3) - SQRT(2))/2",
        None,
    ),
    (
        "(1 + 2*#i)^(3/2)",
        "-SQRT(2)*SQRT(5*SQRT(5) - 11)/2 + SQRT(2)*#i*SQRT(5*SQRT(5) + 11)/2",
        None,
    ),
    (
        "1/SQRT(1 + 2*#i)",
        "SQRT(10)*SQRT(SQRT(5) + 1)/10 - SQRT(10)*#i*SQRT(SQRT(5) - 1)/10",
        None,
    ),
    ("(-1)^(1/8)*(-1)^(1/5)*SQRT(1 + #i)", "(-1)^(13/40)*SQRT(1 + #i)", None),
    ("SQRT(a + b*#i)", "SQRT(a + #i*b)", None),
    (
        "SQRT(x + #i)",
        "SQRT(2)*SQRT(SQRT(x^2 + 1) + x)/2 + SQRT(2)*#i*SQRT(SQRT(x^2 + 1) - x)/2",
        None,
    ),
    (
        "SQRT(x - 2*#i)",
        "SQRT(2)*SQRT(SQRT(x^2 + 4) + x)/2 - SQRT(2)*#i*SQRT(SQRT(x^2 + 4) - x)/2",
        None,
    ),
    (
        "SQRT(x^2 + #i*y)",
        "SQRT(2)*SQRT(SQRT(x^4 + y^2) + x^2)/2"
        " + SQRT(2)*#i*SQRT(SQRT(x^4 + y^2) - x^2)*SIGN(y)/2",
        None,
    ),
    (
        "SQRT(x + #i*y)",
        "SQRT(2)*SQRT(SQRT(x^2 + y^2) + x)/2 + SQRT(2)*#i*SQRT(SQRT(x^2 + y^2) - x)/2",
        declared("y :epsilon Real (0, inf)"),
    ),
    ("SQRT(-x^2 + #i*y)", "SQRT(-x^2 + #i*y)", None),
    (
        "SQRT(a + #i*ABS(b))",
        "SQRT(2)*SQRT(SQRT(a^2 + b^2) + a)/2 + SQRT(2)*#i*SQRT(SQRT(a^2 + b^2) - a)/2",
        None,
    ),
    ("SQRT(x - #i*y^2)", "SQRT(x - #i*y^2)", None),
    ("SQRT(LN(x) + #i)", "SQRT(LN(x) + #i)", None),
    ("SQRT(x + #i)", "SQRT(x + #i)", COMPLEX_X),
]


@pytest.mark.parametrize(("text", "expected", "context"), RECTANGULAR_ROOTS, ids=str)
def test_a_square_root_of_a_complex_sum_is_written_in_rectangular_form(
    text, expected, context
):
    assert simp(text, context) == expected


#: A square root of a negative number is the imaginary unit times the root of its
#: absolute value, as Derive 6 writes it whatever the radicand, so that an answer shows
#: its real and imaginary parts: the first five are Derive 6's answers. An equation in
#: one stands, though a real `x` is never imaginary.
IMAGINARY_ROOTS = [
    ("SQRT(-3)", "SQRT(3)*#i"),
    ("SQRT(1 - SQRT(5))", "#i*SQRT(SQRT(5) - 1)"),
    ("#i*SQRT(SQRT(5) - 1)", "#i*SQRT(SQRT(5) - 1)"),
    ("SQRT(-2 - SQRT(2))", "#i*SQRT(SQRT(2) + 2)"),
    ("#i*SQRT(2 + SQRT(2))", "#i*SQRT(SQRT(2) + 2)"),
    ("[x = SQRT(1 - SQRT(5))]", "[x = #i*SQRT(SQRT(5) - 1)]"),
    # In an exponent too, on either side of a derivative.
    (
        "#e^(SQRT(1 - SQRT(5))*x)",
        "COS(SQRT(SQRT(5) - 1)*x) + #i*SIN(SQRT(SQRT(5) - 1)*x)",
    ),
    (
        "DIF(#e^(x*SQRT(1 - SQRT(5))), x)",
        "-SQRT(SQRT(5) - 1)*(SIN(SQRT(SQRT(5) - 1)*x) - #i*COS(SQRT(SQRT(5) - 1)*x))",
    ),
    # A sum with a variable, proved negative for every value of it.
    ("SQRT(a - SQRT(a^2 + 1))", "#i*SQRT(SQRT(a^2 + 1) - a)"),
]


@pytest.mark.parametrize(("text", "expected"), IMAGINARY_ROOTS, ids=str)
def test_the_imaginary_unit_is_taken_out_of_a_square_root(text, expected):
    assert simp(text) == expected


#: A complex number is written as its real part plus its imaginary part, also a solution,
#: and a factor before the two parts stays one, as before any sum. Derive 6 keeps the parts
#: of `LN(3)/LN(2) + 2*pi*#i/LN(2)` apart too, but multiplies a factor into them: it gives
#: `12^(1/3)*(-1/2 + SQRT(3)*#i/2)` as `-12^(1/3)/2 + 2^(2/3)*3^(5/6)*#i/2`.
RECTANGULAR_NUMBERS = [
    ("12^(1/3)*(-1/2 + SQRT(3)*#i/2)", "-12^(1/3)*(1 - SQRT(3)*#i)/2"),
    ("LN(3)/LN(2) + 2*pi*#i/LN(2)", "LN(3)/LN(2) + 2*#i*pi/LN(2)"),
    (
        "SOLVE(x^3 = 12, x)",
        "x = 12^(1/3) OR x = -12^(1/3)*(1 - SQRT(3)*#i)/2 OR x = -12^(1/3)*(1 + "
        "SQRT(3)*#i)/2",
    ),
    ("SQRT(3)*(1 + #i)", "SQRT(3)*(1 + #i)"),
    ("SQRT(3) + SQRT(3)*#i", "SQRT(3) + SQRT(3)*#i"),
    ("(LN(3) + 2*pi*#i)/LN(2)", "LN(3)/LN(2) + 2*#i*pi/LN(2)"),
    # As `5^(1/3)*(1 + SQRT(2))` is `5^(1/3)*(SQRT(2) + 1)`.
    ("5^(1/3)*(1 + #i)", "5^(1/3)*(1 + #i)"),
    (
        "2*SQRT(2) + #i*(2*SQRT(2) - 1)*ZETA(3/2)",
        "2*SQRT(2) + #i*(2*SQRT(2) - 1)*ZETA(3/2)",
    ),
    ("x*(1 + #i)", "(1 + #i)*x"),
]


@pytest.mark.parametrize(("text", "expected"), RECTANGULAR_NUMBERS, ids=str)
def test_a_complex_number_is_its_real_part_plus_its_imaginary_part(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "factored", "polynomial"),
    [
        (
            "FACTOR(x^2 - 5*x + 7, Complex)",
            "(x - (5 - SQRT(3)*#i)/2)*(x - (5 + SQRT(3)*#i)/2)",
            "x^2 - 5*x + 7",
        ),
        (
            "2*FACTOR(x^2 - 5*x + 7, Complex)",
            "2*(x - (5 - SQRT(3)*#i)/2)*(x - (5 + SQRT(3)*#i)/2)",
            "2*x^2 - 10*x + 14",
        ),
    ],
)
def test_simplifying_a_product_of_conjugate_factors(text, factored, polynomial):
    # FACTOR keeps the roots visible. Entering its answer as an ordinary
    # product lets Simplify multiply the conjugates back together.
    assert simp(text) == factored
    assert simp(factored) == polynomial
    assert simp(polynomial) == polynomial


#: The coefficients of 1 and #i each have their own normal form.
RECTANGULAR_VALUES = [
    ("(a + #i*b)^2", "a^2 - b^2 + 2*#i*a*b"),
    ("#i*(a + #i*b)", "-b + #i*a"),
    ("(x + #i*y)*(x - #i*y)", "x^2 + y^2"),
    # Each part has its own denominator, unless a real factor stands before the two.
    ("1/(a + #i*b)", "a/(a^2 + b^2) - #i*b/(a^2 + b^2)"),
    ("(a + #i*c)/b", "a/b + #i*c/b"),
    ("1/(x/y + #i)", "y*(x - #i*y)/(x^2 + y^2)"),
    ("1/((x + #i)*(x - #i)^2)", "x/(x^2 + 1)^2 + #i/(x^2 + 1)^2"),
    # A real factor stays one, as in any product.
    ("x*(y + #i)", "x*(y + #i)"),
    ("c/(a + #i*b)", "c*(a - #i*b)/(a^2 + b^2)"),
    ("(x^2 + 1)/(x + #i)", "x - #i"),
    ("(a + b)*x + #i*(a + b)", "(a + b)*(x + #i)"),
    ("LN(3)*SQRT(SQRT(5) + 1)*(x + #i*y)", "SQRT(SQRT(5) + 1)*LN(3)*(x + #i*y)"),
    # The parts typed apart stay apart.
    (
        "SQRT(3)*2^(2/3)*(SQRT(a^2 + 1) - SQRT(b^2 + 1))/12"
        " + 2^(2/3)*#i*(SQRT(a^2 + 1) + SQRT(b^2 + 1))/4",
        "SQRT(3)*2^(2/3)*(SQRT(a^2 + 1) - SQRT(b^2 + 1))/12"
        " + 2^(2/3)*#i*(SQRT(a^2 + 1) + SQRT(b^2 + 1))/4",
    ),
    # The identities see the two parts.
    ("1/(COS(x) + #i*SIN(x))", "COS(x) - #i*SIN(x)"),
    # A power or product is multiplied out while its length can still be read.
    ("(x + #i)^4", "x^4 - 6*x^2 + 1 + 4*#i*(x^3 - x)"),
    ("1/(x + #i)^300", "1/(x + #i)^300"),
    ("(x + #i)^2000", "(x + #i)^2000"),
    ("(2 + #i)^3000*x", "(2 + #i)^3000*x"),
    ("(a + b*#i + c + d*#i + x)^12", "(x + a + c + #i*(b + d))^12"),
    # A minus taken out of a sum negates both rectangular coefficients.
    ("y*(#i*(COS(x) - 1) - SQRT(2))/2", "-y*(SQRT(2) + #i*(1 - COS(x)))/2"),
    # A number is proved real like any kernel, and a power of a negative one is not.
    ("1/((-8)^(1/3) - 1 + SQRT(3)*#i)", "-SQRT(3)*#i/6"),
    ("1/((-1)^(1/4) - SQRT(2)/2 + SQRT(2)*#i/2)", "-SQRT(2)*#i/2"),
    (
        "1/(y + (-1)^(1/3) + #i*x)",
        "(2*y + 1)/(2*(x^2 + SQRT(3)*x + y^2 + y + 1))"
        " - #i*(2*x + SQRT(3))/(2*(x^2 + SQRT(3)*x + y^2 + y + 1))",
    ),
    ("1/(y + (1 - pi)^(1/3) + #i*x)", "1/(y + (1 - pi)^(1/3) + #i*x)"),
    ("1/(y + (-2)^SQRT(2) + #i*x)", "1/(y + (-2)^(SQRT(2)) + #i*x)"),
    ("SIN(a + #i*b)", "SIN(a)*COSH(b) + #i*COS(a)*SINH(b)"),
    ("RE(SIN(x + #i*y))", "SIN(x)*COSH(y)"),
    ("IM(SIN(x + #i*y))", "COS(x)*SINH(y)"),
    ("a*(SIN(x + #i*y) + 1)", "a*(SIN(x)*COSH(y) + 1 + #i*COS(x)*SINH(y))"),
    ("COS(x + #i*y)", "COS(x)*COSH(y) - #i*SIN(x)*SINH(y)"),
    ("LN(x + #i*y)", "LN(x^2 + y^2)/2 + #i*ATAN(y, x)"),
    ("LN(#i*y)", "LN(ABS(y)) + #i*pi*SIGN(y)/2"),
    ("LN((x+#i)^2)", "LN(x^2 + 1) + #i*ATAN(2*x, x^2 - 1)"),
    ("LN(1/(x+#i))", "-LN(x^2 + 1)/2 + #i*(2*ATAN(x) - pi)/2"),
    ("IM(LN(x - #i*(y^2 + 1)))", "ATAN(x/(y^2 + 1)) - pi/2"),
    ("EXP(LN(x + #i*y))", "x + #i*y"),
    ("SINH(x+#i*y)", "SINH(x)*COS(y) + #i*COSH(x)*SIN(y)"),
    ("COSH(x+#i*y)", "COSH(x)*COS(y) + #i*SINH(x)*SIN(y)"),
    ("LN(x + #i*SQRT(y))", "LN(x + #i*SQRT(y))"),
    ("SQRT(a + #i*b)", "SQRT(a + #i*b)"),
    # Rationalizing the quotient would make it undefined at x = -1.
    ("(a + #i*b)/(SQRT(x) + #i)", "(a + #i*b)/(SQRT(x) + #i)"),
    ("LN(x)*(x + #i)^2", "(x + #i)^2*LN(x)"),
    ("#e^(#i*x) + (x + #i)^2", "COS(x) + x^2 - 1 + #i*(SIN(x) + 2*x)"),
    ("inf + #i", "inf + #i"),
]


@pytest.mark.parametrize(("text", "expected"), RECTANGULAR_VALUES, ids=str)
def test_a_complex_value_is_its_real_part_plus_its_imaginary_part(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(("tangent", "sine", "cosine"), [
    ("TAN", "SIN", "COS"), ("TANH", "SINH", "COSH"),
])
def test_complex_tangents_agree_with_the_quotient(tangent, sine, cosine):
    z = "(x + #i*y)"
    answer = simp(tangent + z)
    assert tangent not in answer
    assert simp(answer) == answer
    assert simp(f"{tangent}{z} - {sine}{z}/{cosine}{z}") == "0"


@pytest.mark.parametrize(("text", "equivalent"), [
    ("LN(SQRT(x+#i*y))", "LN(x+#i*y)/2"),
    ("LN((x+#i*y)^(1/3))", "LN(x+#i*y)/3"),
    ("LN(1/SQRT(x+#i*y))", "-LN(x+#i*y)/2"),
    ("LN(SQRT(x+#i))", "LN(x+#i)/2"),
    ("LN(3*SQRT(x+#i))", "LN(3)+LN(x+#i)/2"),
    ("LN(EXP(x)*(x+#i*y))", "x+LN(x+#i*y)"),
    ("LN((x+#i*y)/(a+#i*b))", "LN((x^2+y^2)/(a^2+b^2))/2+#i*ATAN(a*y-b*x,a*x+b*y)"),
    ("ATAN(y*(a^2+1),x*(a^2+1))", "ATAN(y,x)"),
    ("ATAN(y/a^2,x/a^2)", "ATAN(y,x)"),
    ("ATAN(x^2*y,x^3)", "ATAN(y,x)"),
])
def test_logarithms_expose_the_same_modulus_and_phase(text, equivalent):
    answer = simp(text)
    assert answer == simp(equivalent)
    assert simp(answer) == answer


def test_a_phase_and_its_complement_agree_off_the_real_axis():
    assert simp("ATAN(y,x) - (pi*SIGN(y)/2 - ATAN(x/y))") == "0"
    assert simp("SUBST(ATAN(y,x), [x,y], [-1,0])") == "pi"


def test_a_positive_scale_multiplies_the_whole_squared_modulus():
    answer = simp("LN(2*(x+#i*y))")
    assert answer == "LN(4*(x^2 + y^2))/2 + #i*ATAN(y, x)"
    assert answer == simp("LN(x+#i*y)+LN(2)")
    assert simp(answer) == answer


def test_a_positive_scale_keeps_its_absolute_value_on_branch_any():
    context = Context(branch=Branch.ANY)
    answer = simp("LN(ABS(a))+LN(x+#i*y)", context)
    assert "LN(ABS(a))" in answer
    assert simp(answer, context) == answer


def test_rectangular_wave_generated_from_a_logarithm():
    context = Context(trigonometry=Direction.EXPAND)
    answer = simp("SIN(LN(SQRT(x+#i*y)))", context)
    assert answer == simp("SIN(LN(x+#i*y)/2)", context)
    assert simp(answer, context) == answer


def test_conjugate_logs_only_cancel_their_phases_off_the_cut():
    answer = simp("LN(x - #i*y) + LN(x + #i*y)")
    assert simp(f"SUBST({answer}, [x, y], [-1, 0])") == "2*#i*pi"


@pytest.mark.parametrize("text", [
    "(x + #i)^2", "1/(x + #i)", "#e^(#i*x)", "SIN(x + #i*y)", "LN(x + #i*y)",
], ids=str)
def test_a_value_with_a_complex_variable_is_left_whole(text):
    assert simp(text, COMPLEX_X) == text


@pytest.mark.parametrize(("text", "expected"), RECTANGULAR_PRODUCTS, ids=str)
def test_a_product_of_complex_powers_is_one_number_in_rectangular_form(text, expected):
    assert simp(text) == expected


#: A power with a complex exponent is its principal value, `#e^(z*LN(b))`. An
#: exponential of a rational multiple of `pi*#i` is written in rectangular form when
#: the cosine and sine have simple values, like a root of -1 above.
COMPLEX_CONSTANTS = [
    ("#i^#i", "#e^(-pi/2)"),
    ("(-1)^#i", "#e^(-pi)"),
    ("#i^(2*#i)", "#e^(-pi)"),
    ("#i^(1 + #i)", "#i*#e^(-pi/2)"),
    # The logarithm of the value recovers the exponent.
    ("LN(#i^#i)", "-pi/2"),
    ("#i^#i^#i", "#i^#e^(-pi/2)"),
    ("(2*#i)^#i", "#e^(-pi/2 + #i*LN(2))"),
    ("(1 + #i)^#i", "#e^(-pi/4 + #i*LN(2)/2)"),
    # A positive base keeps its power, the shorter spelling.
    ("2^#i", "2^#i"),
    ("pi^#i", "pi^#i"),
    ("#e^(#i*pi/3)", "1/2 + SQRT(3)*#i/2"),
    ("#e^(#i*pi/4)", "SQRT(2)/2 + SQRT(2)*#i/2"),
    ("#e^(2*pi*#i/3)", "-1/2 + SQRT(3)*#i/2"),
    ("#e^(-#i*pi/4)", "SQRT(2)/2 - SQRT(2)*#i/2"),
    ("#e^(1 + #i*pi/3)", "#e*(1 + SQRT(3)*#i)/2"),
    ("#e^(pi*#i/3 + LN(2))", "1 + SQRT(3)*#i"),
    ("#e^(#i*pi/3)*x", "(1 + SQRT(3)*#i)*x/2"),
    # Fifths and sevenths of a turn have no simple rectangular form, and one radian
    # is not a rational part of a turn.
    ("#e^(#i*pi/5)", "#e^(#i*pi/5)"),
    ("#e^(#i*pi/7)", "#e^(#i*pi/7)"),
    ("#e^#i", "COS(1) + #i*SIN(1)"),
    # A cosine or sine of a complex number is split around its real angle, and the
    # powers of `#e` collected over the lowest (Derive).
    ("COS(pi + #i)", "-(#e^2 + 1)*#e^(-1)/2"),
    (
        "COS(pi/3 + #i)",
        "(#e^2 + 1)*#e^(-1)/4 - SQRT(3)*#i*(#e^2 - 1)*#e^(-1)/4",
    ),
    ("COS(1 + #i)", "COS(1)*COSH(1) - #i*SIN(1)*SINH(1)"),
]


@pytest.mark.parametrize(("text", "expected"), COMPLEX_CONSTANTS, ids=str)
def test_a_complex_constant_is_written_as_its_principal_value(text, expected):
    assert simp(text) == expected


#: In a logarithm's argument, the lowest power of `#e` comes out as a term, since it is
#: positive (Derive, FUN.MTH).
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LN(1 - #e^(-1))", "LN(#e - 1) - 1"),
        ("LN(#e^(-1) + #e^(-2))", "LN(#e + 1) - 2"),
    ],
    ids=str,
)
def test_a_power_of_e_leaves_a_logarithm(text, expected):
    assert simp(text) == expected


#: A root of a polynomial that is a perfect power is taken, with only the absolute
#: values a real variable needs: intervals can settle them, a positive base needs
#: none, and a complex variable is left alone.
PERFECT_POWERS = [
    ("SQRT(x^2 + 2*x + 1)", "ABS(x + 1)", None),
    ("SQRT(x^2 - 2*x + 1)", "ABS(x - 1)", None),
    ("SQRT(4*x^2 + 4*x + 1)", "ABS(2*x + 1)", None),
    ("SQRT(x^2/4 + x + 1)", "ABS(x + 2)/2", None),
    ("SQRT(2*x^2 + 4*x + 2)", "SQRT(2)*ABS(x + 1)", None),
    ("SQRT(x^2 + 2*x*y + y^2)", "ABS(x + y)", None),
    ("SQRT(x^4 + 2*x^2 + 1)", "x^2 + 1", None),
    ("(x^2 + 2*x + 1)^(3/2)", "(x + 1)^2*ABS(x + 1)", None),
    ("(x^4 + 4*x^3 + 6*x^2 + 4*x + 1)^(1/4)", "ABS(x + 1)", None),
    ("SQRT(x^2 + 2*x + 1) + SQRT(x^2 - 2*x + 1)", "ABS(x - 1) + ABS(x + 1)", None),
    ("SQRT(x^2 + 2*x + 1)", "x + 1", POSITIVE_X),
    ("SQRT(x^2 + 2*x + 1)", "-x - 1", declared("x :epsilon Real (-inf, -1)")),
    ("SQRT(x^2 + 2*x + 1)", "SQRT(x^2 + 2*x + 1)", COMPLEX_X),
    # A polynomial in a variable's root, the root nonnegative where the variable is.
    ("SQRT(x - 2*SQRT(x) + 1)", "ABS(SQRT(x) - 1)", POSITIVE_X),
    ("SQRT(4*x + 4*SQRT(x) + 1)", "2*SQRT(x) + 1", POSITIVE_X),
    # Coefficients with roots of rationals in them, factored over the field the roots
    # span (Derive User Group Newsletter 64, Morley.dfw).
    ("SQRT(3*x^2 + 2*SQRT(3)*x*y + y^2)", "ABS(SQRT(3)*x + y)", None),
    ("SQRT(2*x^2 + 2*SQRT(2)*x + 1)", "ABS(SQRT(2)*x + 1)", None),
    ("SQRT(x^2 + 2*SQRT(2/3)*x + 2/3)", "ABS(x + SQRT(6)/3)", None),
    ("SQRT(x^2 + 2*(SQRT(2) + SQRT(3))*x + 5 + 2*SQRT(6))", "ABS(x + SQRT(3) + SQRT(2))",
     None),
    ("SQRT(x^2 + 2*2^(1/4)*x + SQRT(2))", "ABS(x + 2^(1/4))", None),
    ("(3*x^2 + 2*SQRT(3)*x + 1)^(3/2)", "(SQRT(3)*x + 1)^2*ABS(SQRT(3)*x + 1)", None),
    ("SQRT(3*x^2 + 2*SQRT(3)*x + 1)", "SQRT(3)*x + 1", POSITIVE_X),
    ("SQRT(-3*x^2 - 2*SQRT(3)*x - 1)", "#i*ABS(SQRT(3)*x + 1)", None),
    # A power that is a factor comes out of the root, which keeps the rest.
    ("SQRT(x^3 + x^2)", "SQRT(x + 1)*ABS(x)", None),
    ("SQRT((x^2 + 2*x*y + y^2)*(x + 1))", "SQRT(x + 1)*ABS(x + y)", None),
    ("SQRT((3*x^2 + 2*SQRT(3)*x*y + y^2)*(x + 1))", "SQRT(x + 1)*ABS(SQRT(3)*x + y)",
     None),
    ("(x^3 + x^2)^(3/2)", "x^2*(x + 1)^(3/2)*ABS(x)", None),
    ("SQRT(x^3 + x^2)", "x*SQRT(x + 1)", POSITIVE_X),
    ("SQRT(x^3 + x^2)", "SQRT(x^3 + x^2)", COMPLEX_X),
    (
        "SQRT(21*x^4 + (14*SQRT(3) + 9)*x^3*y + (6*SQRT(3) + 1)*x^2*y^2 + 15*x^2"
        " + (3 - 4*SQRT(3))*x*y^3 + 10*SQRT(3)*x*y - 2*y^4 + 5*y^2)"
        " - ABS(SQRT(3)*x + y)*SQRT(7*x^2 + 3*x*y - 2*y^2 + 5)",
        "0",
        None,
    ),
    # A symbolic exponent is taken over a root that is positive.
    ("(4*x + 4*SQRT(x) + 1)^(1/(2*SQRT(x) + 1))", "(2*SQRT(x) + 1)^(2/(2*SQRT(x) + 1))",
     POSITIVE_X),
    # A quotient over an even power, which is positive where it is defined; even powers
    # of ABS come out first, as in the magnitude of a vector.
    ("SQRT(1/x^2 + 2/x + 1)", "ABS(x + 1)/ABS(x)", None),
    ("ABS(x/y)^2", "x^2/y^2", None),
    ("ABS([[a/(b*c), 1/c], [1/c, b/(a*c)]])", "(a^2 + b^2)/(ABS(a)*ABS(b)*ABS(c))", None),
    # The principal cube root of a negative cube is not real, and a negative radicand
    # or one that is not a perfect power has no root to take.
    ("(x^3 + 3*x^2 + 3*x + 1)^(1/3)", "(x^3 + 3*x^2 + 3*x + 1)^(1/3)", None),
    ("SQRT(-x^2 - 2*x - 1)", "#i*ABS(x + 1)", None),
    ("SQRT(x^2 + 1)", "SQRT(x^2 + 1)", None),
]


@pytest.mark.parametrize(("text", "expected", "context"), PERFECT_POWERS, ids=str)
def test_a_root_of_a_perfect_power_is_taken(text, expected, context):
    assert simp(text, context) == expected


def test_an_interval_goes_on_being_computed_with():
    """`INTERVAL` takes part in arithmetic, because sympy's does.

    The result is the range of the operation over every value in the interval, which
    is why the square is `INTERVAL(0, 1)`. Differentiation and integration pass it
    through too, so a limit like this one can be used further.
    """
    assert simp("INTERVAL(-1, 1) + 1") == "INTERVAL(0, 2)"
    assert simp("2*INTERVAL(-1, 1)") == "INTERVAL(-2, 2)"
    assert simp("INTERVAL(-1, 1)^2") == "INTERVAL(0, 1)"
    assert simp("SIN(LIM(SIN(1/x), x, 0))") == "INTERVAL(-SIN(1), SIN(1))"
    assert simp("DIF(y*LIM(SIN(1/x), x, 0), y)") == "INTERVAL(-1, 1)"
    assert simp("INT(LIM(SIN(1/x), x, 0), y)") == "INTERVAL(-1, 1)*y"


#: An undecidable four-argument `IF` yields its unknown clause, which can be a
#: non-expression. Both shapes occur in Derive's utility files: the truth value in
#: `SYMMETRIC_TEST_1` and `B_TYPE`, the relation in `CLAIRAUT`, all in ODE.MTH.
NOT_EXPRESSIONS = [
    ("IF(v = [] OR v = [a], true, false, false)", "false"),
    ("IF(x > 0, y = 1, y = 2, y = 3)", "y = 3"),
]


@pytest.mark.parametrize(("text", "expected"), NOT_EXPRESSIONS, ids=str)
def test_a_rewrite_is_not_asked_about_something_that_is_no_expression(text, expected):
    """A truth value has no numerator and no denominator.

    Gated rewrites are offered whatever the conditional produced, which is not always
    an expression. Splitting a truth value into a ratio makes sympy build a `Mul` of a
    `BooleanFalse` and emit a deprecation warning, which the `try` around each
    rewrite would not catch. The test requires no warnings.
    """
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        answer = simp(text)
    assert answer == expected
    assert [str(w.message) for w in raised] == []


# -- definitions and declarations are inert -----------------------------------

INERT = [
    ("x :epsilon Real", "x :epsilon Real"),
    ("x :epsilon Integer [0, inf)", "x :epsilon Integer [0, inf)"),
    ("u := 2 + 3", "u := 5"),
    ("F(x, y) := x + x", "F(x, y) := 2*x"),
    ("F(x) :=", "F(x) :="),
    # `:==` is read as `:=`.
    ("u :==", "u :="),
    ('"note"', '"note"'),
    ("?", "?"),
    ("2 + 3 =", "5"),
]


@pytest.mark.parametrize(("text", "expected"), INERT, ids=str)
def test_a_definition_keeps_its_shape_and_simplifies_its_value(text, expected):
    assert simp(text) == expected


def test_an_assignment_within_an_expression_stands_for_its_value():
    assert simp("DIF(c := x^2, x)") == "2*x"


def test_a_definition_within_an_expression_stands_for_its_body():
    assert simp("DIF(F(u) := p/u, u)") == "-p/u^2"
    assert simp("2*(F(x) := x^2)") == "2*x^2"


#: Calls to functions declared without a body. Each must come back unchanged, so
#: simplifying a worksheet containing one doesn't damage it.
OPAQUE = [
    "MY_FUNCTION(x, 2)",
    "ANOTHER(1)",
]
OPAQUE_FUNCTIONS = ("MY_FUNCTION", "ANOTHER")


@pytest.mark.parametrize("text", OPAQUE, ids=str)
def test_what_the_engine_has_no_mathematics_for_passes_through(text):
    assert simp(text, state=declaring(*OPAQUE_FUNCTIONS)) == text


#: `FIT` calls that can't be answered: no parameter to solve for, data whose width
#: doesn't match the label vector, and a nonlinear dependence on the parameter. Each
#: comes back unchanged rather than being guessed at.
NO_FIT = [
    "FIT([x, 1], [[1, 2], [3, 4]])",
    "FIT([x, a*x + b], [[1, 2, 3], [3, 4, 5]])",
    "FIT([x, a^2*x], [[1, 2], [3, 4]])",
]


@pytest.mark.parametrize("text", NO_FIT, ids=str)
def test_a_least_squares_fit_of_what_is_no_fit_passes_through(text):
    assert simp(text) == text


# -- substitution -------------------------------------------------------------


def test_an_assigned_variable_is_replaced_by_its_value():
    context = Context(assignments={"u": parse("2*w")})
    assert simp("u + u", context) == "4*w"


def test_a_root_sum_does_not_assume_its_variable_is_real():
    # At a = 1 each logarithm has imaginary part pi. The real-variable identity
    # LN(t^2) = 2*LN(ABS(t)) would lose both phases before the roots are known.
    assert simp("ROOT_SUM(t^2 + a, t, LN(t^2))") == "ROOT_SUM(a + t^2, t, LN(t^2))"
    definition = Definition.of(parse("f(u) := ROOT_SUM(u^2 + a, u, LN(u^2))"))
    assert simp("f(t)", Context(functions={"f": definition})) == (
        "ROOT_SUM(a + t^2, t, LN(t^2))"
    )


def test_a_bound_name_survives_an_assignment_wherever_the_head_binds_it():
    """A root sum binds its variable in both the polynomial and the summand.

    Elsewhere the binding covers only the first argument: a sum's limits and a
    root's index are substituted. But a root sum's polynomial and summand share the
    variable, so an assigned `t` must reach neither; otherwise an integral's answer
    would change when simplified again.
    """
    context = Context(assignments={"t": parse("5")})
    assert simp("ROOT_SUM(t^3 + t + 1, t, t*LN(x - t))", context) == (
        "ROOT_SUM(t^3 + t + 1, t, t*LN(x - t))"
    )
    # Cases that must still be substituted: an index, a limit, a free name.
    assert simp("ROOT_OF(z^5 - z - 1, z, t - 5)", context) == "ROOT_OF(z^5 - z - 1, z, 0)"
    assert simp("SUM(k, k, 1, t)", context) == "15"
    assert simp("SUM(t^2, t, 1, 3)", context) == "14"
    assert simp("t + 1", context) == "6"


def test_a_defined_function_is_replaced_by_its_body():
    context = Context(functions={"ACCELERATION": Definition(("f", "m"), parse("f/m"))})
    assert simp("ACCELERATION(6, 2)", context) == "3"
    # Partial application: an unsupplied parameter stays as its name.
    assert simp("ACCELERATION(6)", context) == "6/m"


def test_a_counted_sum_is_written_out_for_the_recursion_under_it():
    """A sum with a known number of terms is expanded before its summand is evaluated.

    `NONZERO_ROWS` of VECTOR.MTH counts a matrix's rows by summing a recursion over
    `m SUB n_`. With a symbolic index the recursion never terminates. Expanded first,
    each term recurses over one concrete row and terminates.
    """
    state = declaring("NONZERO")
    nonzero = parse(
        "IF(i > DIMENSION(v), 0, IF(v SUB i = 0, NONZERO(v, i + 1), 1, 1))", state
    )
    rows = parse("SUM(NONZERO(m SUB k, 1), k, 1, DIMENSION(m))", state)
    context = Context(
        functions={
            "NONZERO": Definition(("v", "i"), nonzero),
            "ROWS": Definition(("m",), rows),
        }
    )
    assert simp("ROWS([[1, 0], [0, 0], [0, 3]])", context) == "2"


def defining(**definitions):
    """A context with these functions, each given as `F=("u, v", "body")`."""
    state = declaring(*definitions)
    return Context(
        functions={
            name: Definition(
                tuple(p.strip() for p in params.split(",")), parse(body, state)
            )
            for name, (params, body) in definitions.items()
        }
    )


#: NUMBER.MTH's RECURRENCE.
RECURRENCE = (
    "u, v, w, m",
    "REVERSE_VECTOR(ITERATE(APPEND([u], v), v, w, m - DIMENSION(w)))",
)

#: Calls whose argument mentions a variable the body gives values to. As in Derive, the
#: argument is evaluated first, and its value is evaluated again at each value the body
#: gives the variable, never the argument as written.
REWRITTEN_ARGUMENTS = [
    ({"T": ("u, v, m", "ITERATE([u], v, [1], m)")}, "T(w SUB 1 + 1, w, 2)", "[3]"),
    ({"F": ("p, v, d", "VECTOR(p, v, d)")}, "F([a, b, c] SUB k, k, 3)", "[a, b, c]"),
    ({"T": ("u, x", "ITERATE(u, x, [3, 4], 1)")}, "T(DIMENSION(x), x)", "2"),
    ({"R": RECURRENCE}, "R(v SUB 1 + v SUB 2, v, [1, 1], 6)", "[1, 1, 2, 3, 5, 8]"),
    # ORTH_POL.MTH's CHEBYCHEV_T_LIST.
    (
        {"R": RECURRENCE},
        "R(2*x*v SUB 1 - v SUB 2, v, [x, 1], 4)",
        "[1, x, 2*x^2 - 1, 4*x^3 - 3*x]",
    ),
    # TENSOR.MTH's vNestx: the vector's index is the `n`th name of a parameter.
    (
        {"NEST": ("p, w, d, n", "IF(n < 1, p, NEST(VECTOR(p, w SUB n, d), w, d, n-1))")},
        "NEST(a + b, [a, b], 2, 2)",
        "[[2, 3], [3, 4]]",
    ),
    # TENSOR.MTH's OD_T, by way of vNestx: a derivative in an element of a vector of
    # variables, taken once its index is known.
    (
        {"G": ("u, v", "DIF(u, v)"), "H": ("u, v", "VECTOR(u, v, 2)")},
        "H(G(a*b, [a, b] SUB k), k)",
        "[b, a]",
    ),
    # TAY_ODE.MTH's TAY_ODE1_AUX: the derivatives are taken before the body iterates
    # over `x`, so the iteration substitutes into `[x^2, 2*x]`. Checked in Derive.
    (
        {"Q": ("z, x", "ITERATES(x + z SUB 2, x, 1, 1)")},
        "Q(ITERATES(DIF(w, x), w, x^2, 1), x)",
        "[1, 3]",
    ),
    (
        {
            "Q": ("z, x", "ITERATES(x + z SUB 2, x, 1, 1)"),
            "P": ("f, x", "Q(ITERATES(DIF(w, x), w, f, 1), x)"),
        },
        "P(x^2, x)",
        "[1, 3]",
    ),
    # TENSOR.MTH's TF_T: the elements of a matrix, selected by indices the nesting
    # binds. The long entries, which no index reaches, are not written out and read
    # back for each index, but they are still the elements selected.
    (
        {"NEST": ("p, w, d, n", "IF(n < 1, p, NEST(VECTOR(p, w SUB n, d), w, d, n-1))")},
        "NEST([[SIN(t)^7*r + COS(t)^5, SIN(t)^3 - r^2*COS(t)^4],"
        " [r*COS(t)^6 - SIN(t)^5, r^3*SIN(t)*COS(t)^3 + 1]] SUB b SUB a, [a, b], 2, 2)",
        "[[r*SIN(t)^7 + COS(t)^5, r*COS(t)^6 - SIN(t)^5],"
        " [SIN(t)^3 - r^2*COS(t)^4, r^3*SIN(t)*COS(t)^3 + 1]]",
    ),
    # The conditional is decided before anything is bound. Checked in Derive.
    (
        {"NEST": ("p, w, d, n", "IF(n < 1, p, NEST(VECTOR(p, w SUB n, d), w, d, n-1))")},
        "NEST(IF(a = b, 0, 7, 7), [a, b], 2, 2)",
        "[[7, 7], [7, 7]]",
    ),
]


@pytest.mark.parametrize(("functions", "text", "expected"), REWRITTEN_ARGUMENTS, ids=str)
def test_an_argument_is_evaluated_again_where_the_body_binds_its_variable(
    functions, text, expected
):
    assert simp(text, defining(**functions)) == expected


def test_a_recursive_calls_argument_is_evaluated_once():
    # PSERIES.MTH's QUOT_S recurses over a vector it extends with a sum of its
    # elements. Evaluated anew at each level and index, it takes exponential time.
    body = "IF(n = 0, c, W(APPEND(c, [SUM(ELEMENT(c, i), i, DIMENSION(c))]), n-1))"
    context = defining(W=("c, n", body))
    start = time.perf_counter()
    assert simp("W([1], 10)", context) == "[1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]"
    assert time.perf_counter() - start < 5


def test_a_derivative_in_an_element_not_yet_known_stands():
    # Taken in the unevaluated element it would be 0, the derivative of a constant.
    assert simp("DIF(a*b, [a, b] SUB k)") == "DIF(a*b, [a, b] SUB k)"
    assert simp("DIF(a*b, [a, b] SUB 2)") == "a"
    context = defining(G=("u, v", "DIF(u, v)"))
    assert simp("G(a*b, [a, b] SUB k)", context) == "DIF(a*b, [a, b] SUB k)"


@pytest.mark.parametrize(
    "text", ["SB(u, v, a) := ITERATE(u, v, a, 1)", "G(u, v) := DIF(u, v)"], ids=str
)
def test_a_definition_shows_a_binding_over_a_parameter_as_written(text):
    # Its variable is whatever a call supplies, which the other arguments may mention.
    assert simp(text) == text


def test_a_definition_works_out_a_binding_over_a_parameter_nothing_else_mentions():
    """No other parameter can bring the variable in, so the body is the derivative,
    the integral or the sum, as simplified at the call."""
    assert simp("g(x) := DIF(x^3, x)") == "g(x) := 3*x^2"
    assert simp("H(x) := INT(x^2, x)") == "H(x) := x^3/3"
    context = defining(f=("x", "80*x/(x^2 + k^2)"))
    assert simp("fa(x) := DIF(f(x), x)", context) == (
        "fa(x) := 80*(k^2 - x^2)/(x^2 + k^2)^2"
    )


def test_two_spellings_of_one_variable_are_one_variable():
    """Case-insensitively, `x` and `X` name the same thing.

    The spelling in a tree depends on what was declared when it was parsed:
    `X := ELEMENT(x, 1)` declares `X` but mentions `x` first, so the tree holds both.
    The session's symbol table unifies them, and the answer uses its spelling.
    """
    state = ParseState()
    parsed = parse_expression("[a:=, b:=, c:=, X := ELEMENT(x, 1)]", state)
    for declaration in parsed.declarations:
        state.declare(declaration)
    answer = simplify(parsed.node, Context(), state)
    assert answer.text == "[a :=, b :=, c :=, X := ELEMENT(X, 1)]"
    # Without a symbol table the tree stays as parsed.
    assert simplify(parsed.node, Context()).text.endswith("X := ELEMENT(x, 1)]")


def test_an_assignment_that_reaches_itself_stops():
    state = ParseState()
    state.declare(VariableDeclaration("pn", True))
    context = Context(assignments={"pn": parse("pn + 1", state)})
    assert simp("pn", context, state) == "pn + 1"


# -- Simplify works on a subexpression ----------------------------------------


def test_a_subtree_simplifies_on_its_own():
    # The session simplifies the highlighted subexpression, so the engine must not
    # assume it has a whole entry.
    node = parse("1 + (2*x + 3*x)")
    assert simplify(node.children[1], Context()).text == "5*x"


def test_a_result_carries_a_tree_whose_spans_index_its_text():
    result = simplify(parse("(x + 1)*(x - 1) + 1"), Context())
    assert result.text[result.node.start : result.node.end] == result.text
    assert to_sexpr(result.node) == to_sexpr(parse(result.text))


# -- from Soft Warehouse's own demo scripts -----------------------------------
#
# `artifacts/sessions/derive-3.14-dos/*.DMO` are the annotated demos shipped with the
# original, which together make a good capability test for Simplify. These are their
# cases, in author notation, with this engine's answers.

DEMO_NUMBERS = [
    ("5 (9 - 3) / 2", "15"),
    ("(2/27)^(2/3)", "2^(2/3)/9"),
    ("SQRT(-1)", "#i"),
    ("(1 + 2 #i) (3 + #i)", "1 + 7*#i"),
    # A complex denominator is rationalized.
    ("(2 + #i) / (#i + 1)", "3/2 - #i/2"),
    ("SQRT(55/36 + 4/3 #i)", "4/3 + #i/2"),
    ("inf + inf + 5", "inf"),
    # Two nested radicals that denest only separately.
    ("SQRT(5 + SQRT 24) + SQRT(5 - SQRT 24)", "2*SQRT(3)"),
]

DEMO_ALGEBRA = [
    ("(x+a)^2-2*a*x", "x^2 + a^2"),
    # The tenth power stays folded while the square around it is expanded.
    ("(x + (a + 1)^10)^2 - (a + 1)^20", "x^2 + 2*x*(a + 1)^10"),
    (
        "((a*n + b*m)^2 + (a*m - b*n)^2) / ((a*p + b*q)^2 + (a*q - b*p)^2)",
        "(m^2 + n^2)/(p^2 + q^2)",
    ),
    (
        "((p*x^2+(k-s)*x+r)^2-(p*x^2+(k+s)*x+r)^2)"
        "/((p*x^2+(k+t)*x+r)^2-(p*x^2+(k-t)*x+r)^2)",
        "-s/t",
    ),
    # The common fifth power is factored out; the point is the cofactor, not the
    # factor order, which is sympy's.
    (
        "2 (x^2 - y^2)^6 - (x^2 - y^2)^5(2 x^2 - 3)",
        "(x^2 - y^2)^5*(3 - 2*y^2)",
    ),
]

DEMO_FUNCTIONS = [
    ("LN 6 - LN 2", "LN(3)"),
    ("LN 16 / LN 8", "4/3"),
    ("LN (1 + #i)", "LN(2)/2 + #i*pi/4"),
    ("LOG (10^3, 10)", "3"),
    ("LOG x", "LN(x)"),
    ("LN EXP x", "x"),
    ("4 (2^z)^2 - 4^(z+1)", "0"),
    ("a^(x+1) - a a^x", "0"),
    ("SIGN 5", "1"),
    ("ABS (x^2)", "x^2"),
    ("(ABS x)^2", "x^2"),
    # The demo's closing statistics. A numeric coefficient distributes, so the
    # average is written termwise where the manual writes one quotient. The average
    # of 1/1 through 1/10 is the tenth harmonic number over 10.
    ("AVERAGE (x, y, z)", "x/3 + y/3 + z/3"),
    ("AVERAGE (VECTOR (1/k, k, 1, 10))", "7381/25200"),
    ("RMS ([2, 3, 5])", "SQRT(114)/3"),
    # The unbiased sample variance of two values, and its square root, which comes
    # out of the radical because the variance is a square.
    ("VAR (x, y)", "(x - y)^2/2"),
    ("STDEV (x, y)", "SQRT(2)*ABS(x - y)/2"),
]

DEMO_TRIGONOMETRY = [
    ("COS (17/6 pi)", "-SQRT(3)/2"),
    ("SIN (-30 deg)", "-1/2"),
    (
        "(1 - (COS x)^2)^4 (1 - (SIN x)^2)^3 ((SIN x)^2 + (COS x)^2)^5",
        "SIN(x)^8*COS(x)^6",
    ),
    ("(COS (a/2) + SIN (a/2))^2", "SIN(a) + 1"),
    ("1/(1+TAN(a)*TAN(a/2))", "COS(a)"),
    ("CSC (2x) (2 (COS (x/2))^2 - 1)", "1/(2*SIN(x))"),
    ("(1 + SIN a) * (1 + SEC a) / ((1 + COS a) * (1 + CSC a))", "TAN(a)"),
    ("(TAN a)^2 / (1 + (TAN a)^2) * (1 + (COT a)^2) / (COT a)^2", "TAN(a)^2"),
    ("TAN ATAN x", "x"),
    ("ATAN (-1, -1)", "-3*pi/4"),
    ("ASIN (-1/2)", "-pi/6"),
    ("ACOS (- 1 / SQRT 2)", "3*pi/4"),
    ("ASIN (x/SQRT(x^2 + 1))", "ATAN(x)"),
    # TRIG.DMO answers `ASIN(x)`, which is wrong where `ABS(x) > 1`: at `x = 2` the arc
    # tangent is `ATAN(-2*#i/SQRT(3))`, `-pi/2 - #i*LN(SQRT(3) + 2)`, a half turn from
    # `ASIN(2)`. So unlike Derive, the arc stays for a real `x` not declared in [-1, 1].
    ("ATAN (x/SQRT(1-x^2))", "ATAN(x/SQRT(1 - x^2))"),
    ("ASEC (1/x)", "ACOS(x)"),
]

DEMO_CALCULUS = [
    ("LIM (((x + h)^3 - x^3) / h, h, 0)", "3*x^2"),
    ("LIM (x^(1/x), x, inf)", "1"),
    ("LIM ((a^x - b^x) / x, x, 0)", "LN(a) - LN(b)"),
    ("LIM (1/x, x, 0, -1)", "-inf"),
    # A numeric coefficient distributes over the sum, so the text reads back as
    # the same expression.
    ("INT (x^2, x, a, b)", "b^3/3 - a^3/3"),
    ("INT (1/SQRT x, x, 0, b^2)", "2*ABS(b)"),
    ("INT (INT (x y, y, 0, SQRT (r^2 - x^2)), x, 0, r)", "r^4/8"),
    # The constant of integration makes the answer continuous at `a = 0`, where
    # Derive's `SIN(a*x^3 + b)/(3*a)` is undefined.
    ("INT (x^2 COS (a x^3 + b), x)", "(SIN(a*x^3 + b) - SIN(b))/(3*a)"),
    ("TAYLOR (#e^x, x, 0, 5)", "x^5/120 + x^4/24 + x^3/6 + x^2/2 + x + 1"),
    ("TAYLOR (LN COS (a x), x, 0, 7)", "-a^6*x^6/45 - a^4*x^4/12 - a^2*x^2/2"),
    # The closed form keeps the summation formula's factored shape, as the demo's
    # screen shows.
    ("SUM (k, k, 0, n)", "n*(n + 1)/2"),
    ("SUM (k^3, k, 0, n)", "n^2*(n + 1)^2/4"),
    ("SUM (2^-k, k, 0, inf)", "2"),
    ("PRODUCT (2 k, k, 1, n)", "2^n*n!"),
]

DEMO_MATRICES = [
    # The table of squares and cubes the demo opens with.
    (
        "VECTOR([x,x^2,x^3],x,1,8)",
        "[[1, 1, 1], [2, 4, 8], [3, 9, 27], [4, 16, 64], [5, 25, 125], "
        "[6, 36, 216], [7, 49, 343], [8, 64, 512]]",
    ),
    ("IDENTITY_MATRIX(3)", "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"),
    ("[[a,b,c],[1,2,3]] SUB 1 SUB 2", "b"),
    ("[[a,b,c],[1,2,3]] SUB 2", "[1, 2, 3]"),
    ("2*[[a,2],[3,b]]+[[1,3],[a,-b]]", "[[2*a + 1, 7], [a + 6, b]]"),
    ("[2,a,5] . [2*a,3,-1]", "7*a - 5"),
    # `.` is the matrix product wherever the shapes conform, the dot product being
    # a special case.
    ("[[a,b],[c,d]] . [[x],[y]]", "[[a*x + b*y], [c*x + d*y]]"),
    ("[[a,b],[c,d]] . [[a,b],[c,d]]^(-1)", "[[1, 0], [0, 1]]"),
    (
        "[[a,b],[c,d]]^(-1) . [[e],[f]]",
        "[[(d*e - b*f)/(a*d - b*c)], [(a*f - c*e)/(a*d - b*c)]]",
    ),
    # The outer product, built with the same operator.
    (
        "[[a],[b],[c]] . [[2,3,4]]",
        "[[2*a, 3*a, 4*a], [2*b, 3*b, 4*b], [2*c, 3*c, 4*c]]",
    ),
    ("CROSS([1,2,3],[a,b,c])", "[2*c - 3*b, 3*a - c, b - 2*a]"),
    ("DET([[2,3],[a,b]])", "2*b - 3*a"),
    ("TRACE([[a,b],[1,2]])", "a + 2"),
    ("[[a,b,c],[1,2,3]]`", "[[a, 1], [b, 2], [c, 3]]"),
    (
        "[[a,b],[2,3]]^(-1)",
        "[[3/(3*a - 2*b), -b/(3*a - 2*b)], [-2/(3*a - 2*b), a/(3*a - 2*b)]]",
    ),
    # A singular but consistent system: the zero row leaves the second unknown
    # arbitrary, and the first row reads `x + 2*y = 3`.
    ("ROW_REDUCE([[2,4],[3,6]],[[6],[9]])", "[[1, 2, 3], [0, 0, 0]]"),
    ("CHARPOLY([[a,b],[b,a]],z)", "z^2 - 2*a*z + a^2 - b^2"),
    # With no variable given, the answer is the eigenvalues themselves. Derive lists
    # the two in the opposite order.
    ("EIGENVALUES([[a,b],[b,a]])", "[a - b, a + b]"),
    # The demo's vector calculus, in default Cartesian x, y, z. It ends with a
    # cross-check: the vector potential of the curl computed two lines above gives
    # back the original vector.
    ("GRAD(x+y^2+z^3)", "[1, 2*y, 3*z^2]"),
    ("DIV([1,2*y,3*z^2])", "6*z + 2"),
    ("LAPLACIAN(x+y^2+z^3)", "6*z + 2"),
    ("CURL([y^2,2*x*z,0])", "[-2*x, 0, 2*z - 2*y]"),
    ("POTENTIAL([1,2*y,3*z^2])", "x + y^2 + z^3"),
    ("VECTOR_POTENTIAL([-2*x,0,2*z-2*y])", "[y^2, 2*x*z, 0]"),
]

DEMO = (
    DEMO_NUMBERS
    + DEMO_ALGEBRA
    + DEMO_FUNCTIONS
    + DEMO_TRIGONOMETRY
    + DEMO_CALCULUS
    + DEMO_MATRICES
)


@pytest.mark.parametrize(("text", "expected"), DEMO, ids=str)
def test_a_case_from_the_demo_scripts(text, expected):
    assert simp(text) == expected


# -- totality -----------------------------------------------------------------

#: One expression per node kind the parser can build. `PARAMS` and `INTERVAL` are
#: covered inside the definition and the declaration that contain them.
KINDS = [
    "2/3",
    "x",
    '"note"',
    "?",
    "x - y + 2",
    "2*x*y",
    "x/y",
    "x^2",
    "a . b",
    "-x",
    "±x",
    "x!",
    "a`",
    "x SUB 1",
    "|x|",
    "SIN(x)",
    "SIN x",
    "SIN^2 x",
    "[1, 2, 3]",
    "{1, ..., n} UNION {a}",
    "x = 1",
    "NOT p",
    "p AND q",
    "p OR q",
    "p XOR q",
    "p IMP q",
    "p IFF q",
    "m ROW 2",
    "u := 5",
    "F(x, y) := x + y",
    "x :epsilon Real",
    "x :epsilon Real [0, inf)",
    "x + 1 =",
    "'(x + 1)",
]


def test_every_node_kind_reaches_simplify():
    covered = set()
    for text in KINDS:
        stack = [parse(text)]
        while stack:
            node = stack.pop()
            covered.add(node.kind)
            stack.extend(node.children)
    assert covered == set(Kind)


@pytest.mark.parametrize("text", KINDS, ids=str)
def test_a_construct_survives_being_simplified(text):
    once = simplify(parse(text), Context())
    assert simplify(once.node, Context()).text == once.text


@pytest.mark.parametrize("name", sorted(BUILTIN_FUNCTIONS), ids=str)
def test_every_builtin_survives_being_simplified(name):
    """Simplify is total over builtins: none raises or loses its arguments.

    This doesn't claim they compute anything; many don't yet.
    """
    text = f"{name}(x, 2)"
    once = simplify(parse(text), Context())
    assert simplify(once.node, Context()).text == once.text


# -- invariants over every case above -----------------------------------------

#: Every case this module and its siblings state: the input, the expected answer,
#: the context, and the functions declared when its test reads it.
EVERY_CASE = [
    *(
        (text, expected, None, ())
        for text, expected in ARITHMETIC + RATIONAL + RADICALS + SURDS + COMBINATORIAL
    ),
    *(
        (text, expected, context, tuple(context.functions) if context else ())
        for text, expected, context in (
            *DOMAINS,
            *TRIGONOMETRY,
            *LOGARITHMS,
            *POWERS_OF_LOGARITHMS,
            *CONDITIONALS,
        )
    ),
    *(
        (text, expected, None, ())
        for text, expected in CALCULUS
        + INFINITE_SUMS
        + SPECIAL
        + VECTORS
        + LINEAR_ALGEBRA
        + VECTOR_CALCULUS
        + GENERATED
        + SELECTED
        + ITERATION
        + STATISTICS
        + STRUCTURE
        + DECOMPOSITION
        + NUMBER_THEORY
        + INDICATOR_AND_NORMAL
        + LOGIC
        + TRUTH_TABLES
        + INERT
        + APPROXIMATED
        + DEMO
    ),
    *((text, text, None, OPAQUE_FUNCTIONS) for text in OPAQUE),
]


def _every_answer() -> list[tuple[str, Context | None, tuple[str, ...], bool]]:
    """The distinct answers of `EVERY_CASE`: the expected text, the context, the
    functions declared, and whether a second Simplify of it is still to be checked.

    Skip the second Simplify for answers already checked by the case
    itself or by `test_idempotence.py`, which also covers truth tables.
    """
    answers: dict[tuple[str, tuple[str, ...]], list[tuple[Context | None, list[str]]]]
    answers = {}
    for text, expected, context, functions in EVERY_CASE:
        under = answers.setdefault((expected, functions), [])
        inputs = next((inputs for other, inputs in under if other == context), None)
        if inputs is None:
            under.append((context, inputs := []))
        inputs.append(text)
    return [
        (
            expected,
            context,
            functions,
            not (
                expected in inputs
                or (context is None and (expected, functions) in DEFAULT_ANSWERS)
            ),
        )
        for (expected, functions), under in answers.items()
        for context, inputs in under
    ]


EVERY_ANSWER = _every_answer()


def _is_a_fixed_point_of_printing(node, text, context):
    twice = from_sympy(to_sympy(node, context), context)
    assert twice.text == text
    assert to_sexpr(twice.node) == to_sexpr(node)


@pytest.mark.parametrize(
    ("answer", "context", "functions", "unsettled"),
    EVERY_ANSWER,
    ids=[f"{answer}-{context}" for answer, context, _, _ in EVERY_ANSWER],
)
def test_a_result_is_a_fixed_point_of_printing_and_of_simplify(
    answer, context, functions, unsettled
):
    """An answer survives print/parse unchanged, and a second Simplify doesn't change it.

    The first is what the worksheet relies on: results are stored as text and read
    back, so a change would make a label refer to a different expression than the
    one shown. The second is what "fully simplified" means.

    The answer isn't computed here. Its text is the expected text of the cases that
    state it, and it reads back as its tree, which `simp` checks where a case computes
    it; so the tree read here, as the case's test reads its input, is the answer's.
    It is simplified again only if `unsettled` (see `_every_answer`).
    """
    context = context or Context()
    state = declaring(*functions)
    node = parse(answer, state)
    _is_a_fixed_point_of_printing(node, answer, context)
    if unsettled:
        assert simplify(node, context, state).text == answer


def test_a_heading_heads_its_column_only_while_it_is_a_heading():
    """A truth table's column headings stay unsimplified inside the table. Once on
    the worksheet the table is an ordinary matrix, and a second Simplify simplifies
    `p XOR q` like anywhere else."""
    once = simplify(parse("TRUTH_TABLE(p, q, p XOR q)"), Context())
    assert once.text.startswith("[[p, q, p XOR q], ")
    again = simplify(once.node, Context())
    assert again.text.startswith("[[p, q, NOT p AND q OR p AND NOT q], ")


#: Answers whose form a step left for the next Simplify to finish: a sum put over one
#: denominator in a quotient not then written in normal form, a product collected
#: beside a piecewise factor, a polynomial in a call that trigsimp factored once
#: multiplied out, the content of a numerator taken out of the sums inside its terms,
#: and a logarithm split off where a coefficient multiplied it.
SETTLED_AT_ONCE = [
    ("(-6144*t*#e^(3*t) + 1536*#e^(3*t))*#e^(-4*t)", "1536*#e^(-t)*(1 - 4*t)"),
    ("1536*(1 - 4*t)*#e^(-t)", "1536*#e^(-t)*(1 - 4*t)"),
    ("6*t*#e^(-t) + 3*#e^(-t)", "3*#e^(-t)*(2*t + 1)"),
    ("x^3*SIGN(3 - x)/3 - 9*SIGN(3 - x)", "(x^3 - 27)*SIGN(3 - x)/3"),
    ("INT(x^2*SIGN(3 - x), x)", "(x^3 - 27)*SIGN(3 - x)/3"),
    ("(SIN(a) + 2)^3/3 - 8/3", "SIN(a)^3/3 + 2*SIN(a)^2 + 4*SIN(a)"),
    ("(8*x^2*y + 12*x^2 + 2*x + 2)/(z + 1)", "2*(2*x^2*(2*y + 3) + x + 1)/(z + 1)"),
    ("-2*(x^2*(8*y + 12) + x + 1)/(z + 1)", "-2*(4*x^2*(2*y + 3) + x + 1)/(z + 1)"),
    ("x + LN(2/(#e^x + 1))/a", "LN(2/(#e^x + 1))/a + x"),
]


@pytest.mark.parametrize(("text", "expected"), SETTLED_AT_ONCE, ids=str)
def test_an_answer_is_settled_by_one_simplify(text, expected):
    once = simp(text)
    assert once == expected
    assert simp(once) == once


#: Corpus expressions that settle only on a second pass are listed in
#: `test_simplify_corpus.py`, next to the sweep that finds them.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1/LIM(SIGN(t), t, 0)", "±1"),
        ("-LIM(SIGN(t), t, 0)", "±1"),
        ("LIM(SIGN(t), t, 0)^2", "1"),
        ("LIM(SIGN(t), t, 0)^3", "±1"),
        ("3*a*LIM(SIGN(t), t, 0)", "±3*a"),
    ],
)
def test_plus_or_minus_takes_in_signs_and_odd_powers(text, expected):
    """`±u` is `u` times an unknown sign, so multiplying it by anything keeps the sign
    unknown and an even power loses it."""
    assert simp(text) == expected


def test_an_equation_with_an_infinite_side_and_a_variable_stands():
    """A variable is finite, and `inf - 1/x` is `inf`, but `x = inf` is no falsehood."""
    assert simp("x = inf") == "x = inf"
    assert simp("x = inf - 1/x") == "x = inf"
    assert simp("[2 = inf, inf = inf]") == "[false, true]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("COS(2*x) + COS(4*x)/4", "COS(2*x) + COS(4*x)/4"),
        ("SIN(2*x) + SIN(4*x)/2", "SIN(2*x) + SIN(4*x)/2"),
        ("SIN(x)^6 + COS(x)^6 + 3*SIN(x)^2*COS(x)^2", "1"),
        ("SIN(3*x)/SIN(x)", "2*COS(2*x) + 1"),
    ],
)
def test_multiple_angles_are_transformed_under_auto_only_where_that_cancels(
    text, expected
):
    """Auto requires a clear cancellation, so the FOURIER series in INT_APPS.MTH
    keep their harmonics."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("COS(pi + #i)", "-(#e^2 + 1)*#e^(-1)/2"),
        ("INT(x*#e^(-x), x, 0, 1)", "(#e - 2)*#e^(-1)"),
        ("SINH(2*x)/COSH(x)", "#e^x - #e^(-x)"),
        ("COSH(1/COS(x))", "#e^(1/COS(x))/2 + #e^(-1/COS(x))/2"),
        ("3*SECH(SEC(x))", "6*#e^(1/COS(x))/(#e^(2/COS(x)) + 1)"),
        ("INT(SINH(a*x)^2, x)", "(#e^(2*a*x) - #e^(-2*a*x) - 4*a*x)/(8*a)"),
    ],
)
def test_exponentials_of_variables_stay_terms_while_powers_of_e_are_collected(
    text, expected
):
    """`#e` to a number is collected over its lowest power like a variable; exponentials
    of variables stay separate terms outside a denominator (Derive)."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(29446391*LN(2) - 1)/x", "(29446391*LN(2) - 1)/x"),
        ("13*LN(2) - 1", "13*LN(2) - 1"),
        ("3*LN(2) + LN(5)", "LN(40)"),
        ("LN(3)*x + LN(5)", "LN(3)*x + LN(5)"),
    ],
)
def test_a_coefficient_goes_into_a_logarithm_only_when_logarithms_combine(
    text, expected
):
    """A lone `k*LN(a)` beside other terms stays, as in Derive; a large `k` would build
    a number of millions of digits."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("r*(COS(t)^2 - 1)", "-r*SIN(t)^2"),
        ("SIN(x)^2 - 1", "-COS(x)^2"),
        ("1/TAN(x)", "COT(x)"),
        ("COS(x)/SIN(x)", "COT(x)"),
    ],
)
def test_a_cancelling_square_and_a_reciprocal_tangent_are_written_as_derive_does(
    text, expected
):
    """A Pythagorean rewrite that removes a term is a cancellation, which Auto applies
    though it is no shorter; TENSOR1's Christoffel symbols show it. A reciprocal
    tangent is the cotangent."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # `+-inf` is either infinity, which one unknown: what has no single value for
        # either is undefined.
        ('#e^(("+-"inf)*c)', "?"),
        ('MIN(x, "+-"inf)', "?"),
        ('MAX(["+-"inf, 2])', "?"),
        ('"+-"inf*x + 3', "±inf*x + 3"),
        # A test against `?` is undecided unless the other side is a value of its own.
        ("IF(x = ?, 1, 2, 3)", "3"),
        ("IF(3 = ?, 1, 2, 3)", "3"),
        ("IF(? = 0, 1, 2, 3)", "3"),
        ("? = 0", "? = 0"),
        ("IF(? = ?, 1, 2, 3)", "1"),
        # An ordering with `?` is undecided.
        ("IF(ABS(?) >= 0, 1, 2, 3)", "3"),
        ("IF(? > 0, 1, 2, 3)", "3"),
        # A constant has no inverse.
        ("ITERATE(0, y, 0, -1)", "?"),
        ("ITERATES(5, y, 0, -2)", "[0, ?, ?]"),
        # Without a single inverse, the equation is solved at each value and its first
        # solution taken.
        ("ITERATE(pi*u*(8 - 2*u^2/3), u, 0, -1)", "-2*SQRT(3)"),
        # A command's answer in a test compares as its value.
        ("IF(SOLVE(2 = 2) = true, 1, 2, 3)", "1"),
        ("SELECT(SOLVE(n = 2) /= true, n, 1, 3)", "[1, 3]"),
        # The variable of a limit is a variable while the limit's body is worked out,
        # so the terms are taken before the point is substituted.
        ("LIM(TERMS(a*x^2*y + a*x*y), [x, y], [1, 1])", "[a, a]"),
    ],
    ids=str,
)
def test_undefined_and_command_answers_in_tests(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Euler's formula where a wave of the same angle stands beside the exponential.
        ("#e^(-#i*w*t) + #i*SIN(w*t)", "COS(t*w)"),
        ("p*(#e^(#i*x) - #i*SIN(x))", "p*COS(x)"),
        ("#e^x + SIN(x)", "#e^x + SIN(x)"),
        # A line that is a convex combination of the others plus a constant of the right
        # sign never decides MIN or MAX.
        (
            "MIN(-x - y + 1, -(x + 7*y - 19)/13, (5*x + y + 7)/3)",
            "-ABS(8*x/3 + 4*y/3 + 4/3)/2 + x/3 - y/3 + 5/3",
        ),
        ("MIN(x, 2*x, 3*x)", "2*x - ABS(x)"),
        # Orderings settled by the range of the difference over every real value.
        ("4 - 3*COS(t)^2 > 0", "true"),
        ("IF(2 + SIN(t) > 0, 1, 2)", "1"),
        ("SIN(t) > 0", "SIN(t) > 0"),
    ],
    ids=str,
)
def test_identities_that_hold_for_every_value(text, expected):
    assert simp(text) == expected


# -- the forms Derive 6.10 writes --------------------------------------------

DEGREES = Context(angle=Angle.DEGREE)
DECIMAL = Context(notation=Notation.DECIMAL)

#: Answers written as Derive 6.10 writes them, each rule with a variant or two of its own.
DERIVE_FORMS = [
    # An exponential factor comes before the other factors but variables.
    ("INT(x*#e^x, x)", "#e^x*(x - 1)", None),
    ("DIF(#e^x*SIN(x), x)", "#e^x*(COS(x) + SIN(x))", None),
    ("#e^(2*x)*(x + 1)/3", "#e^(2*x)*(x + 1)/3", None),
    ("(x + 1)*2^x", "2^x*(x + 1)", None),
    ("#e^(-x)*(x + 1)", "#e^(-x)*(x + 1)", None),
    ("SIN(x)*(x + 1)*#e^x", "#e^x*(x + 1)*SIN(x)", None),
    ("LN(x)*#e^x", "#e^x*LN(x)", None),
    ("x*#e^x", "x*#e^x", None),
    # A common exponential factor is taken out of a sum, a number left in front of a
    # polynomial and put into a sum of other terms.
    ("x*#e^x + #e^x", "#e^x*(x + 1)", None),
    ("x*2^x + 2^x", "2^x*(x + 1)", None),
    ("SIN(x)*#e^x + #e^x", "#e^x*(SIN(x) + 1)", None),
    ("#e^x*SIN(x)/2 - #e^x*COS(x)/2", "#e^x*(SIN(x) - COS(x))/2", None),
    ("(SIN(x) - COS(x))*#e^x/2", "#e^x*(SIN(x) - COS(x))/2", None),
    ("(x*SIN(x) - COS(x))*#e^x/2", "#e^x*(x*SIN(x) - COS(x))/2", None),
    (
        "-a*#e^(a*x)/(2*x) - #e^(a*x)/(2*x^2)",
        "-#e^(a*x)*(a*x + 1)/(2*x^2)",
        None,
    ),
    ("INT(#e^x*SIN(x), x)", "#e^x*(SIN(x) - COS(x))/2", None),
    ("INT(#e^x*COS(x), x)", "#e^x*(COS(x) + SIN(x))/2", None),
    ("(x^2 + 1)*#e^x/2", "#e^x*(x^2 + 1)/2", None),
    ("x*#e^x/2 + #e^x/2", "#e^x*(x + 1)/2", None),
    ("y - x*#e^(-y) - #e^(-y)", "y - #e^(-y)*(x + 1)", None),
    ("#e^x*(x + 1) + #e^(2*x)", "#e^(2*x) + #e^x*(x + 1)", None),
    ("(x + 1)*SIN(x)/2", "(x + 1)*SIN(x)/2", None),
    ("(x + 1)*LN(x)", "(x + 1)*LN(x)", None),
    # The order of calls of one variable in a sum.
    ("x + ATAN(x) + LN(x) + SIN(x) + #e^x", "ATAN(x) + #e^x + LN(x) + SIN(x) + x", None),
    ("x + COS(x) + #e^x + ABS(x)", "ABS(x) + #e^x + COS(x) + x", None),
    (
        "x + TAN(x) + ASIN(x) + ACOS(x) + SINH(x) + COSH(x) + SIGN(x) + 2^x + x^x",
        "SIGN(x) + x^x + 2^x + #e^x + TAN(x) + x + pi/2",
        None,
    ),
    ("SIGN(x) + ATAN(x) + ABS(x)", "(x + 1)*SIGN(x) + ATAN(x)", None),
    ("FLOOR(x) + SIGN(x)", "SIGN(x) + FLOOR(x)", None),
    ("FLOOR(y) + ACOS(y)", "FLOOR(y) + ACOS(y)", None),
    ("FLOOR(x) + #e^x", "FLOOR(x) + #e^x", None),
    ("ASIN(x) + ACOS(2*x) + ATAN(x) + x", "ACOS(2*x) + ASIN(x) + ATAN(x) + x", None),
    # In a product, the reverse.
    ("FLOOR(x)*COS(x)", "COS(x)*FLOOR(x)", None),
    ("ACOS(x)*SIN(x)", "SIN(x)*ACOS(x)", None),
    # An odd function times the sign of its real argument is the function of the
    # argument's absolute value.
    ("ATAN(x)*SIGN(x)", "ATAN(ABS(x))", None),
    ("2*SIGN(x - 1)*SIN(x - 1)", "2*SIN(ABS(x - 1))", None),
    ("SIGN(x)*COS(x)", "SIGN(x)*COS(x)", None),
    ("SIGN(x)*ATAN(x)^2", "SIGN(x)*ATAN(x)^2", None),
    # Smaller forms: the arc tangent's numeric content in front, a square root before
    # a cube root, a square root taken into Cardano's cube roots.
    (
        "INT(1/(x^3 + 1), x)",
        "SQRT(3)*ATAN(SQRT(3)*(2*x - 1)/3)/3 - LN(x^2 - x + 1)/6 + LN(x + 1)/3",
        None,
    ),
    (
        "INT(1/(x^3 - 1), x)",
        "-SQRT(3)*ATAN(SQRT(3)*(2*x + 1)/3)/3 - LN(x^2 + x + 1)/6 + LN(x - 1)/3",
        None,
    ),
    ("INT(1/(x^2 + x + 1), x)", "2*SQRT(3)*ATAN(SQRT(3)*(2*x + 1)/3)/3", None),
    (
        "SOLUTIONS((x^3 - 2)*(x - 1), x)",
        "[1, 2^(1/3), -2^(1/3)*(1 - SQRT(3)*#i)/2, -2^(1/3)*(1 + SQRT(3)*#i)/2]",
        None,
    ),
    ("3^(1/3)*SQRT(2)*x", "SQRT(2)*3^(1/3)*x", None),
    ("2*3^(1/3)", "2*3^(1/3)", None),
    ("SQRT(3)*(SQRT(2) + 1)^(1/3)", "SQRT(3)*(SQRT(2) + 1)^(1/3)", None),
    # Under Degree, a multiple of pi is written in degrees, except in a power, a
    # denominator or a function's argument.
    ("ASIN(x) + ACOS(x)", "90 DEG", DEGREES),
    ("ATAN(1/2) + ATAN(1/3)", "45 DEG", DEGREES),
    ("pi", "180 DEG", DEGREES),
    ("2*pi", "360 DEG", DEGREES),
    ("x + pi", "x + 180 DEG", DEGREES),
    ("x - pi/2", "x - 90 DEG", DEGREES),
    ("pi/7", "(180/7) DEG", DEGREES),
    ("pi*x", "x*180 DEG", DEGREES),
    ("pi*#i", "#i*180 DEG", DEGREES),
    ("pi*x/7", "x*(180/7) DEG", DEGREES),
    ("x*SIN(x)*pi", "x*180 DEG*SIN(x)", DEGREES),
    ("pi/(2*x)", "90 DEG/x", DEGREES),
    ("[pi, x = pi/3]", "[180 DEG, x = 60 DEG]", DEGREES),
    ("pi^2", "pi^2", DEGREES),
    ("x/pi", "x/pi", DEGREES),
    ("SQRT(pi)", "SQRT(pi)", DEGREES),
    ("IF(x > 0, pi, 0)", "IF(x > 0, pi, 0)", DEGREES),
    ("APPROX(pi)", "3.141592653", DEGREES),
    # Under Decimal, a rational coefficient is a decimal, cut short or not.
    ("SQRT(465)/15", "0.06666666666*SQRT(465)", DECIMAL),
    ("10541/11111*x", "0.9486994869*x", DECIMAL),
    ("x/3", "0.3333333333*x", DECIMAL),
    ("1/(3*x)", "0.3333333333/x", DECIMAL),
    ("SQRT(2.5)", "0.5*SQRT(10)", DECIMAL),
]


@pytest.mark.parametrize(("text", "expected", "context"), DERIVE_FORMS, ids=str)
def test_an_answer_is_written_as_derive_writes_it(text, expected, context):
    assert simp(text, context) == expected


def test_the_complex_roots_of_a_cubic_are_written_over_the_real_one_s_cube_roots():
    """The same two cube roots serve all three solutions, even on rereading."""
    u, v = "(12*SQRT(93) - 108)^(1/3)", "(12*SQRT(93) + 108)^(1/3)"
    answer = simp("SOLVE(x^3 + x + 1 = 0, x)")
    assert answer == (
        f"x = {u}/6 - {v}/6"
        f" OR x = {v}/12 - {u}/12 + SQRT(3)*#i*({v} + {u})/12"
        f" OR x = {v}/12 - {u}/12 - SQRT(3)*#i*({v} + {u})/12"
    )
    assert simp(answer) == answer
    assert "SQRT(3)*#i*((4*SQRT(5) + 4)^(1/3)" in simp("SOLUTIONS(x^3 + 3*x - 1, x)")
