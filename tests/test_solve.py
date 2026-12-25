"""What soLve, `SOLVE` and `SOLUTIONS` must produce.

Like the Simplify and Factor cases, these go from author text to author text. soLve
appends a list of entries, so every case gives the whole list; an empty list is a real
expectation.

Almost every value was checked against the original; the rest are quoted from the 3.14
manual and the 6.1 help. Where the engine deliberately differs, its answer is recorded
and the case says why; nothing is weakened to make a test pass. The deliberate
differences are: the order of the solutions, which soLve, `SOLVE`, `SOLUTIONS`, `NSOLVE`
and `NSOLUTIONS` list in one order, the reals ascending (see `solving._ordered`), and
the last digit of a rounded root.
"""

from __future__ import annotations

import cmath
import itertools

import mpmath
import pytest
import sympy as sp

from rederive.engine.computing import (
    Context,
    domain_of_node,
    simplify,
    solve,
    to_sympy,
)
from rederive.engine import budget, solving
from rederive.engine.context import Angle, Branch, Precision
from rederive.engine.solve import solved
from rederive.model.expr import Kind
from rederive.model.session import Session
from rederive.syntax import ParseState, parse_expression
from rederive.syntax.state import CaseMode, InputMode

EXACT = Context()
APPROXIMATE = Context().with_precision(Precision.APPROXIMATE)
MIXED = Context().with_precision(Precision.MIXED)
DEGREES = Context(angle=Angle.DEGREE)


def parse(text, state=None):
    return parse_expression(text, state or ParseState()).node


def sol(text, variables=(), context=None, bounds=None):
    """Solve `text` and return the entries the worksheet would append."""
    interval = None if bounds is None else (parse(bounds[0]), parse(bounds[1]))
    answers = solve(parse(text), context or EXACT, variables, interval)
    return [answer.text for answer in answers]


# -- equations ----------------------------------------------------------------

EQUATIONS = [
    ("2*x + 3 = 7", ["x = 2"]),
    ("x^2 - 5*x + 6 = 0", ["x = 2", "x = 3"]),
    # A bare expression is solved as `u = 0`. Derive prints `2` before `-2`; here reals
    # are ascending (see the test on ordering below).
    ("x^2 - 4", ["x = -2", "x = 2"]),
    # Complex roots are in rectangular form, with the positive imaginary part of a
    # conjugate pair first, as in the original.
    ("x^2 + 1", ["x = #i", "x = -#i"]),
    ("x^3 - 2*x^2 + x - 2", ["x = 2", "x = #i", "x = -#i"]),
    # The double root at zero is listed once.
    ("x^2*(8*x - 9) = 0", ["x = 0", "x = 9/8"]),
    ("LN(x) = 5", ["x = #e^5"]),
    # Two roots of the substituted quadratic, a conjugate pair, cube to the same
    # number, listed once.
    ("x^(1/3)/3 + 3/x^(1/3) = 1", ["x = -27"]),
    # Unsolvable, so the equation is returned without warning or guess, with the
    # number term on the right, as Derive writes it.
    ("x^5 - x + 1 = 0", ["x^5 - x = -1"]),
    ("COS(x) = x", ["COS(x) - x = 0"]),
    # Derive gives up on this too. Lambert W gives every solution, a family for each
    # square root of 1, on every branch, after the one real root, which is the second
    # family's member on branch 0.
    (
        "3^x = x^2",
        [
            "x = -2*LAMBERTW(LN(3)/2)/LN(3)",
            "x = -2*LAMBERTW(-LN(3)/2, @n1)/LN(3)",
            "x = -2*LAMBERTW(LN(3)/2, @n1)/LN(3)",
        ],
    ),
    # A root on each real branch of Lambert W.
    ("x = LN(x) + 2", ["x = -LAMBERTW(-#e^(-2))", "x = -LAMBERTW(-#e^(-2), -1)"]),
    # A root on every branch of Lambert W, real on branch 0 only, and listed first.
    ("x*EXP(x) = 1", ["x = LAMBERTW(1)", "x = LAMBERTW(1, @n1)"]),
    ("x^x = 2", ["x = #e^LAMBERTW(LN(2))"]),
    # No real root, but a complex one on every branch.
    ("x*EXP(x) = -1", ["x = LAMBERTW(-1, @n1)"]),
    ("x*EXP(x) = a", ["x = LAMBERTW(a, @n1)"]),
    ("x = x + 1", []),
    # Infinity is not a solution: `1/x` only tends to zero.
    ("1/x = 0", []),
    # The first has a family for each square root of 1, after their real members, a
    # negative root and the integers 2 and 4 (see the Lambert W cases); the second holds
    # at 1 and at -1, since `(-1)^(-1)` is -1.
    (
        "2^x = x^2",
        [
            "x = -2*LAMBERTW(LN(2)/2)/LN(2)",
            "x = 2",
            "x = 4",
            "x = -2*LAMBERTW(-LN(2)/2, @n1)/LN(2)",
            "x = -2*LAMBERTW(LN(2)/2, @n1)/LN(2)",
        ],
    ),
    ("x^x = x", ["x = -1", "x = 1"]),
]


@pytest.mark.parametrize(("text", "expected"), EQUATIONS, ids=str)
def test_an_equation_solves_to_one_entry_per_solution(text, expected):
    assert sol(text) == expected


#: Rewriting an equation before solving (combining logarithms, squaring a root) can add
#: extraneous candidates, so each one is checked in the original equation. The
#: principal logarithm of a negative number carries `pi*#i`, which rules out negative
#: candidates here: `LN(-2) + LN(-3)` is `LN(6) + 2*pi*#i`.
EXTRANEOUS = [
    ("LN(x) + LN(x - 1) = LN(6)", ["x = 3"]),
    ("LN(x) + LN(x + 1) = LN(2)", ["x = 1"]),
    ("LN(x - 2) + LN(x - 3) = LN(2)", ["x = 4"]),
    ("LN(x) + LN(x - 3) = LN(4)", ["x = 4"]),
    ("2*LN(x) = LN(x + 2)", ["x = 2"]),
    ("2*LN(x) = LN(4)", ["x = 2"]),
    ("LOG(x, 2) + LOG(x - 2, 2) = 3", ["x = 4"]),
    ("LOG(x, 10) + LOG(x + 21, 10) = 2", ["x = 4"]),
    # Both candidates hold: `LN((-3)^2)` and `2*LN(3)` are both `LN(9)`.
    ("LN(x^2) = 2*LN(3)", ["x = -3", "x = 3"]),
    ("LN(x^2 - 1) = LN(3)", ["x = -2", "x = 2"]),
    # Squaring adds `x = 1` and `x = -1`, where the root is the negated right side.
    ("SQRT(x) = x - 2", ["x = 4"]),
    ("SQRT(x + 5) = x - 1", ["x = 4"]),
    ("SQRT(2*x + 3) = x", ["x = 3"]),
    ("SQRT(x) = -2", []),
    # The candidate holds for some values of a parameter.
    ("SQRT(x) = a", ["x = IF(a >= 0, a^2)"]),
    # An inverse trigonometric function takes back only the angles in its range.
    ("ATAN(x) = a", ["x = IF(-pi/2 < a < pi/2, TAN(a))"]),
    ("2*ATAN(x) = a", ["x = IF(-pi < a < pi, TAN(a/2))"]),
    ("ASIN(x) = a", ["x = IF(-pi/2 <= a <= pi/2, SIN(a))"]),
    ("ACOS(x) = 2*a + 1", ["x = IF(-1/2 <= a <= pi/2 - 1/2, COS(2*a + 1))"]),
    ("ASIN(x) = 2", []),
    # One end of the range holds for every value, `-pi/2 < a^2`, and the other decides.
    (
        "ATAN(x) = a^2",
        ["x = IF(-SQRT(2)*SQRT(pi)/2 < a < SQRT(2)*SQRT(pi)/2, TAN(a^2))"],
    ),
    ("ACOS(x) = #e^a", ["x = IF(a <= LN(pi), COS(#e^a))"]),
    ("ASIN(x) = ABS(a)", ["x = IF(-pi/2 <= a <= pi/2, SIN(ABS(a)))"]),
    ("ATAN(x) = a^2 + 2", []),
    ("ATAN(x) = 1/(a^2 + 1)", ["x = TAN(1/(a^2 + 1))"]),
    # The angle is the one the equation gives, though `TAN(-a)` is written `-TAN(a)`
    # and `COS(-a)` is `COS(a)`.
    ("ATAN(x) = -a", ["x = IF(-pi/2 < a < pi/2, -TAN(a))"]),
    ("ACOS(x) = -a", ["x = IF(-pi <= a <= 0, COS(a))"]),
    ("ACOS(x) = -a^2", ["x = IF(a = 0, 1)"]),
    ("ACOS(x) = -a^2 - 1", []),
    (
        "ATAN(x) = 1 - a^2",
        ["x = IF(-SQRT(2)*SQRT(pi + 2)/2 < a < SQRT(2)*SQRT(pi + 2)/2, -TAN(a^2 - 1))"],
    ),
    (
        "2*ATAN(SQRT(3)*(#e^(SQRT(3)*x) - 1)/(3*(#e^(SQRT(3)*x) + 1))) = a",
        [
            "x = IF(-pi < a < pi, SQRT(3)*LN(-(SQRT(3)*TAN(a/2) + 1)"
            "/(SQRT(3)*TAN(a/2) - 1))/3)"
        ],
    ),
    # Where the equation is a polynomial in the inverse, each of its roots is an angle
    # of a candidate, which is a solution where that angle is in the range.
    (
        "ATAN(x)^2 = a",
        ["x = IF(a < pi^2/4, -TAN(SQRT(a)))", "x = IF(a < pi^2/4, TAN(SQRT(a)))"],
    ),
    (
        "ASIN(x)^2 = a",
        ["x = IF(a <= pi^2/4, -SIN(SQRT(a)))", "x = IF(a <= pi^2/4, SIN(SQRT(a)))"],
    ),
    # `COS(-SQRT(a))` is `COS(SQRT(a))`, a solution where either root is in the range.
    ("ACOS(x)^2 = a", ["x = IF(a <= pi^2, COS(SQRT(a)))"]),
    (
        "ATAN(x)^2 - 3*ATAN(x) + 2 = a",
        [
            "x = IF(a < (pi - 3)^2/4 - 1/4, TAN(SQRT(4*a + 1)/2 + 3/2))",
            "x = IF(a < (pi + 3)^2/4 - 1/4, -TAN(SQRT(4*a + 1)/2 - 3/2))",
        ],
    ),
    (
        "ASIN(x)^2 - ASIN(x) = a",
        [
            "x = IF(a <= pi^2/4 - pi/2, SIN(SQRT(4*a + 1)/2 + 1/2))",
            "x = IF(a <= pi^2/4 + pi/2, -SIN(SQRT(4*a + 1)/2 - 1/2))",
        ],
    ),
    ("ATAN(x)^2 = 4", []),
    # A non-real angle is in the range where its real part is strictly between the
    # bounds, or on the end the branch cut takes for the sign of its imaginary part:
    # `ATAN(#i*t)` is `#i*t` for every real `t`, and at `a = -pi^3` the principal cube
    # root is `pi/2 + #i*SQRT(3)*pi/2`, which ATAN takes back, while it takes
    # `-pi/2 + #i*SQRT(3)*pi/2` to `pi/2 + #i*SQRT(3)*pi/2`.
    ("ATAN(x) = SQRT(a)", ["x = IF(a < pi^2/4, TAN(SQRT(a)))"]),
    ("ATAN(x) = #i*a", ["x = #i*TANH(a)"]),
    ("ATAN(x) = a^(1/3)", ["x = IF(-pi^3 <= a < pi^3/8, TAN(a^(1/3)))"]),
    (
        "ATAN(x)^3 = a",
        [
            "x = IF(-pi^3 <= a < pi^3/8, TAN(a^(1/3)))",
            "x = IF(-pi^3 < a <= pi^3, -TAN(a^(1/3)/2 + SQRT(3)*#i*a^(1/3)/2))",
            "x = IF(-pi^3/8 < a < pi^3, -TAN(a^(1/3)/2 - SQRT(3)*#i*a^(1/3)/2))",
        ],
    ),
    (
        "ACOS(x)^3 = a",
        [
            "x = IF(-8*pi^3 <= a <= 0, COS(a^(1/3)/2 + SQRT(3)*#i*a^(1/3)/2))",
            "x = IF(-8*pi^3 < a <= pi^3, COS(a^(1/3)))",
        ],
    ),
    ("ACOS(x) = SQRT(a)", ["x = IF(a <= pi^2, COS(SQRT(a)))"]),
    ("ASIN(x) = pi/2 - #i*a", ["x = IF(a >= 0, COSH(a))"]),
    # Where the angle can't be taken apart, the condition is where it is real and in
    # the range: `TAN(LN(a))` is a solution at a negative `a` too, which goes unstated.
    ("ATAN(x) = LN(a)", ["x = IF(#e^(-pi/2) < a < #e^(pi/2), TAN(LN(a)))"]),
    # Sympy solves an inequality in an odd root of a value that may be negative wrongly,
    # so an angle with one that can't be taken apart leaves the candidate undecided:
    # at `a = 1/8` the angle is in the range, though sympy says it is nowhere.
    (
        "ATAN(x) = a^(1/3) + SQRT(a + 1)/10",
        ["x = TAN(SQRT(a + 1)/10 + a^(1/3))"],
    ),
    ("ATAN(x) = (a - 1)^(1/3) + SQRT(a)", ["x = TAN((a - 1)^(1/3) + SQRT(a))"]),
    # The principal root of a negative value has a positive real part, so `a^(1/3) + 1`
    # is in the range of SQRT for every `a`, and `a^(1/3) - 1` where `a >= 1` or where
    # `(-a)^(1/3)/2 - 1`, its real part at a negative `a`, isn't negative.
    ("SQRT(x) = a^(1/3) + 1", ["x = (a^(1/3) + 1)^2"]),
    ("SQRT(x) = a^(1/3) - 1", ["x = IF(a >= 1 OR a <= -8, (a^(1/3) - 1)^2)"]),
    ("SQRT(x) = a^(1/3)", ["x = a^(2/3)"]),
    ("SQRT(x) = a^(1/5) + 1", ["x = (a^(1/5) + 1)^2"]),
    ("SQRT(x) = (a - 1)^(1/3) + 1", ["x = ((a - 1)^(1/3) + 1)^2"]),
    ("SQRT(x) = (1 - a)^(1/3) - 1", ["x = IF(a >= 9 OR a <= 0, ((1 - a)^(1/3) - 1)^2)"]),
    ("x^(1/3) = a^(1/3) + 1", ["x = a + 3*a^(2/3) + 3*a^(1/3) + 1"]),
    ("x^(1/3) = a^(1/3) - 1", ["x = IF(a >= 1, a - 3*a^(2/3) + 3*a^(1/3) - 1)"]),
    ("SQRT(x) = 1 + #i*a^(1/3)", ["x = IF(a >= -8*SQRT(3)/9, -(a^(1/3) - #i)^2)"]),
    # `SQRT(a) + 1` is `1 + #i*SQRT(-a)` at a negative `a`, in the range of SQRT for
    # every `a`, and in that of the cube root where `SQRT(-a) <= SQRT(3)`.
    ("SQRT(x) = SQRT(a) + 1", ["x = a + 2*SQRT(a) + 1"]),
    ("SQRT(x) = SQRT(a) - 1", ["x = IF(a >= 1, a - 2*SQRT(a) + 1)"]),
    ("x^(1/3) = SQRT(a) + 1", ["x = IF(a >= -3, a^(3/2) + 3*a + 3*SQRT(a) + 1)"]),
    # The principal cube root of -8 is `1 + SQRT(3)*#i`, so there is no solution.
    ("x^(1/3) = -2", []),
    # As a quadratic in `x^(1/3)` this offers -125 too, whose principal cube root is
    # not -5.
    ("x^(2/3) - 2*x^(1/3) - 35 = 0", ["x = 343"]),
]


@pytest.mark.parametrize(("text", "expected"), EXTRANEOUS, ids=str)
def test_a_candidate_that_does_not_hold_is_no_solution(text, expected):
    assert sol(text) == expected


#: `k*LN(f) - k*LN(g) = r` holds exactly where `f/g = #e^(r/k)` with `g` nonzero: where
#: `f/g` is positive, `f` and `g` have the same argument, so no multiple of `2*pi*#i`
#: comes in. Squaring the quotient, as combining `2*LN(3 - y)` into one logarithm does,
#: would offer `-#e^(-5*x/2)` too, which is no solution.
LOGARITHM_QUOTIENTS = [
    ("LN(1 - y) - LN(1 + y) = x", ["y = (1 - #e^x)/(#e^x + 1)"]),
    ("2*LN(3 - y) - 2*LN(y + 3) + 5*x = 0", ["y = 3*(#e^(5*x/2) - 1)/(#e^(5*x/2) + 1)"]),
    ("LN(y) - LN(y - 1) = x", ["y = #e^x/(#e^x - 1)"]),
    ("LN(y + 2) - LN(y) = LN(3)", ["y = 1"]),
    # `y + 1 = y - 1` has no root, as `LN(y + 1) = LN(y - 1)` has no solution.
    ("LN(y + 1) = LN(y - 1)", []),
    # DUG newsletter 67, free_fall.mth: the falling body's speed, from DSOLVE1. Derive
    # 6 gives `y = 40.62906784*(#e^(0.482905492*x) - 1)/(#e^(0.482905492*x) + 1)`.
    (
        "125*SQRT(19838)*LN(15*SQRT(19838)/52 - y) - 125*SQRT(19838)*LN(y + "
        "15*SQRT(19838)/52) + 8502*x = 0",
        [
            "y = 15*SQRT(19838)*(#e^(3*SQRT(19838)*x/875) - 1)/(52*(#e^(3*SQRT(19838)"
            "*x/875) + 1))"
        ],
    ),
]


@pytest.mark.parametrize(("text", "expected"), LOGARITHM_QUOTIENTS, ids=str)
def test_a_difference_of_logarithms_is_solved_through_their_quotient(text, expected):
    assert sol(text, ("y",)) == expected


def test_a_difference_of_logarithms_with_numeric_coefficients_approximates():
    equation = (
        "125*SQRT(19838)*LN(15*SQRT(19838)/52 - y) - 125*SQRT(19838)*LN(y + "
        "15*SQRT(19838)/52) + 8502*x = 0"
    )
    assert sol(equation, ("y",), APPROXIMATE) == [
        "y = 40.62906784*(#e^(0.4829054920*x) - 1)/(#e^(0.4829054920*x) + 1)"
    ]


#: `ABS` of a real argument is the argument or its negation, so the equation splits into
#: finitely many cases, each over the range where its signs hold. The answer can be a
#: range, written as an inequality.
ABSOLUTE = [
    ("ABS(x - 1) = 2", ["x = -1", "x = 3"]),
    ("ABS(2*x - 3) = 5", ["x = -1", "x = 4"]),
    ("ABS(x) = 3", ["x = -3", "x = 3"]),
    ("ABS(x) = -1", []),
    ("ABS(x^2 - 4) = 0", ["x = -2", "x = 2"]),
    ("ABS(x^2 - 1) = 3", ["x = -2", "x = 2"]),
    ("ABS(x + 1) = ABS(x - 3)", ["x = 1"]),
    ("ABS(x - 1) = ABS(2*x)", ["x = -1", "x = 1/3"]),
    ("ABS(x - 1) + ABS(x + 1) = 4", ["x = -2", "x = 2"]),
    ("ABS(x) = x + 1", ["x = -1/2"]),
    ("ABS(x) + x^2 = 2", ["x = -1", "x = 1"]),
    # An undeclared parameter is real too.
    ("ABS(x - a) = 1", ["x = a - 1", "x = a + 1"]),
    ("ABS(x) = x", ["x >= 0"]),
    ("ABS(x - 1) + ABS(x + 1) = 2", ["-1 <= x <= 1"]),
    # Each periodic family is sampled once, as without the `ABS`.
    ("ABS(SIN(x)) = 1/2", ["x = -5*pi/6", "x = -pi/6", "x = pi/6", "x = 5*pi/6"]),
    # Three `ABS` at once, as a `MAX` on each side gives.
    ("MAX(2 - x^2, x) = MAX(-x, x^3/9)", ["x = -1", "x = 3"]),
]


def test_an_equation_in_abs_keeps_a_cubic_root_of_one_piece():
    """`MAX(2 - x^2, x) = x^3/9` is `x^3 + 9*x^2 - 18 = 0` for `-2 < x < 1`, where one
    of the cubic's roots lies; the other two pieces give -3 and 3."""
    answers = sol("MAX(2 - x^2, x) = x^3/9")
    assert len(answers) == 3
    assert answers[0] == "x = -3" and answers[2] == "x = 3"
    assert "ACOS(-2/3)" in answers[1]


@pytest.mark.parametrize(("text", "expected"), ABSOLUTE, ids=str)
def test_an_equation_in_abs_is_solved_sign_by_sign(text, expected):
    assert sol(text) == expected


def test_a_polynomial_in_a_root_without_radical_roots_is_left_unsolved_at_once():
    # In `p^(1/10)` it is of degree 17, irreducible; Approximate searches for the root.
    text = "7*p^(17/10) - 225000*p^(2/5) = 2625000"
    assert sol(text, ("p",)) == [text]
    over = "80*(7*p^(17/10) - 225000*p^(2/5) - 2625000)/p^2"
    assert len(sol(over, ("p",))) == 1
    assert sol("x^(2/3) - 2*x^(1/3) - 35 = 0", ("x",)) == ["x = 343"]


def test_an_abs_of_a_parameter_is_a_nonnegative_constant():
    found = sol("(t^2 - b^2)/(ABS(b) + t) = 2*a^2/(ABS(b) - t)", ("t",))
    assert len(found) == 3
    assert sol("ABS(b)*x + 1 = 0", ("x",)) == ["x = -1/ABS(b)"]


#: A power of a positive base is solved as a power of `#e`. Each root of the quadratic
#: in `b^x` gives a family of complex solutions, its principal member plus the multiples
#: of a turn of `2*pi*#i` in the exponent. Derive 6.10 lists three members of each, for
#: `2^x = 3` the principal one and those a turn either side of it.
EXPONENTIALS = [
    (
        "3^(2*x) - 4*3^x + 3 = 0",
        ["x = 2*#i*pi*@n1/LN(3)", "x = 1 + 2*#i*pi*@n1/LN(3)"],
    ),
    (
        "2^(2*x) - 5*2^x + 4 = 0",
        ["x = 2*#i*pi*@n1/LN(2)", "x = 2 + 2*#i*pi*@n1/LN(2)"],
    ),
    ("#e^(2*x) - 3*#e^x + 2 = 0", ["x = 2*#i*pi*@n1", "x = LN(2) + 2*#i*pi*@n1"]),
    # `2^x = -2` holds where `x*LN(2)` is `LN(2) + pi*#i`.
    (
        "4^x - 2^(x + 1) - 8 = 0",
        ["x = 2 + 2*#i*pi*@n1/LN(2)", "x = 1 + #i*pi*(2*@n1 + 1)/LN(2)"],
    ),
    (
        "#e^(2*x) - 2*#e^x - 8 = 0",
        ["x = 2*LN(2) + 2*#i*pi*@n1", "x = LN(2) + #i*(2*pi*@n1 + pi)"],
    ),
    ("(1/2)^x = 4", ["x = -2 + 2*#i*pi*@n1/LN(2)"]),
]


def test_an_equation_in_powers_of_a_number_has_its_real_solutions_on_the_real_line():
    """The members of the families of `9^x - 10*3^x + 9 = 0` on the real line are 0 and
    2, the only solutions in real bounds and over the reals."""
    assert sol("9^x - 10*3^x + 9 = 0") == [
        "x = 2*#i*pi*@n1/LN(3)",
        "x = 2 + 2*#i*pi*@n1/LN(3)",
    ]
    assert simp("SOLVE(9^x - 10*3^x + 9 = 0, x, -10, 10)") == "x = 0 OR x = 2"
    assert simp("SOLVE(9^x - 10*3^x + 9 = 0, x, Real)") == "x = 0 OR x = 2"


@pytest.mark.parametrize(("text", "expected"), EXPONENTIALS, ids=str)
def test_an_equation_in_powers_of_a_number_is_solved_through_logarithms(
    text, expected
):
    assert sol(text) == expected


def test_powers_of_parameters_are_solved_through_logarithms_too():
    assert sol("a*b^x = c*d^x", ("x",)) == ["x = (LN(c) - LN(a))/(LN(b) - LN(d))"]


def test_a_polynomial_in_a_function_of_the_variable_is_solved_through_its_roots():
    """`SIN(x)^2 + 1` is zero where `SIN(x)` is `#i` or `-#i`; the factors of the
    product are solved each on its own."""
    # The families of `SIN(x) = #i`, `#i*LN(SQRT(2) + 1)` and `pi - #i*LN(SQRT(2) + 1)`
    # with a step of `2*pi`, and of `SIN(x) = -#i`, the same negated, make two with a
    # step of `pi`.
    assert sol("(x + 1)*(SIN(x)^2 + 1)^2*COS(3*x)^3 = 0") == [
        "x = -1",
        "x = pi*@n1/3 + pi/6",
        "x = pi*@n1 + #i*LN(SQRT(2) + 1)",
        "x = pi*@n1 - #i*LN(SQRT(2) + 1)",
    ]


EQUAL_ARCS = [
    ("ASIN(x) = ATAN(x)", ["x = 0"]),
    ("ACOS(x) = ATAN(x)", ["x = SQRT(2)*SQRT(SQRT(5) - 1)/2"]),
    ("ACOS(x) = ASIN(x)", ["x = SQRT(2)/2"]),
]


@pytest.mark.parametrize(("text", "expected"), EQUAL_ARCS, ids=str)
def test_an_equation_between_two_arcs_is_solved_through_their_tangents(
    text, expected
):
    """The negative root of the tangents' equation is no solution of the arcs'."""
    assert sol(text) == expected


def test_a_solution_is_written_in_its_plainer_spelling():
    """No negated quotient over a negative denominator, and no factored radicand when the
    expanded one is shorter."""
    assert sol("2^x = 3^(x - 1)") == ["x = LN(3)/LN(3/2)"]
    assert sol("5^x = 2^(x + 1)") == ["x = LN(2)/LN(5/2)"]
    assert sol("x^2 + y^2 = r^2", ("y",)) == [
        "y = -SQRT(r^2 - x^2)",
        "y = SQRT(r^2 - x^2)",
    ]


def test_a_logarithm_comes_back_whole():
    """Derive 4.11: `[y=LN(x)]`, which Derive 6.10 lists with the members a turn of
    `2*pi*#i` either side, as for `#e^a = 2`; here it is the family of all of them.
    Sympy writes the solution as `LN(ABS(x)) + #i*PHASE(x)`, the same for nonzero `x`,
    which then defeats integration."""
    assert sol("#e^y = x", ("y",)) == ["y = LN(x) + 2*#i*pi*@n1"]
    assert simplify(parse("SOLVE(#e^y = x, y)"), EXACT).text == (
        "y = LN(x) + 2*#i*pi*@n1"
    )
    # The equation is solved as written, through `#e^(-y) = -x`.
    assert simplify(parse("SOLVE(x + #e^(-y) = 0, y)"), EXACT).text == (
        "y = -LN(-x) + 2*#i*pi*@n1"
    )


def test_a_variable_alone_is_the_equation_that_it_is_zero():
    # InvLaplace finds the pole of a factor `s` of a denominator so.
    assert simp("SOLVE(x, x)") == "x = 0"
    assert simp("SOLUTIONS(x, x)") == "[0]"


def test_a_solution_in_a_function_with_no_name_leaves_the_equation_unsolved():
    # Sympy's inverse error function can't be typed back; the equation stands instead.
    assert sol("ERF(x) = y", ("x",)) == ["ERF(x) - y = 0"]


def test_a_symbolic_equation_solves_for_whichever_variable_was_chosen():
    assert sol("a*x + b = 0", ("x",)) == ["x = -b/a"]
    assert sol("a*x + b = 0", ("a",)) == ["a = -b/x"]


def test_a_cubic_is_solved_in_radicals():
    """Cardano, symbolically: three exact solutions.

    The form is sympy's, not the original's, so the test checks only that there are
    three exact solutions, each satisfying the equation for sample parameter values.
    """
    answers = solve(parse("x^3 + a*x + b = 0"), EXACT, ("x",))
    assert len(answers) == 3
    assert not any("." in answer.text for answer in answers)
    a, b, x = sp.symbols("a b x", real=True)
    for answer in answers:
        root = to_sympy(answer.node, EXACT).rhs
        residual = (x**3 + a * x + b).subs(x, root).subs({a: 2, b: 3})
        assert abs(complex(residual.evalf())) < 1e-9


def test_three_real_roots_are_written_without_an_imaginary_unit():
    """The casus irreducibilis: an irreducible cubic with three real roots.

    In radicals the roots can only be written via cube roots of complex numbers, with
    `#i` terms that cancel but can't be eliminated. Viete's trigonometric form avoids
    this and matches the original.
    """
    assert sol("x^3 - 3*x + 1 = 0", ("x",)) == [
        "x = -2*COS(pi/9)",
        "x = 2*SIN(pi/18)",
        "x = 2*COS(2*pi/9)",
    ]


def test_one_real_root_is_written_in_two_real_cube_roots():
    """Cardano's formula: the real root is `u + v`, a sum of real cube roots, with the
    content of the two radicands taken out as one factor and a negative radicand's sign
    moved in front. The complex pair uses the same two roots."""
    assert sol("x^3 + 3*x + 1 = 0") == [
        "x = 2^(2/3)*((SQRT(5) - 1)^(1/3) - (SQRT(5) + 1)^(1/3))/2",
        "x = 2^(2/3)*((SQRT(5) + 1)^(1/3) - (SQRT(5) - 1)^(1/3)"
        " + SQRT(3)*#i*((SQRT(5) + 1)^(1/3) + (SQRT(5) - 1)^(1/3)))/4",
        "x = 2^(2/3)*((SQRT(5) + 1)^(1/3) - (SQRT(5) - 1)^(1/3)"
        " - SQRT(3)*#i*((SQRT(5) + 1)^(1/3) + (SQRT(5) - 1)^(1/3)))/4",
    ]


@pytest.mark.parametrize(
    ("text", "real"),
    [
        # Both radicands negative, and `SQRT(D)` rational.
        ("x^3 - 6*x + 6 = 0", "x = -2^(1/3) - 2^(2/3)"),
        ("x^3 - 6*x - 6 = 0", "x = 2^(2/3) + 2^(1/3)"),
        # Both radicands negative, `SQRT(D)` irrational.
        (
            "x^3 - 3*x + 3 = 0",
            "x = -2^(2/3)*((SQRT(5) + 3)^(1/3) + (3 - SQRT(5))^(1/3))/2",
        ),
        # The radicands `32*SQRT(5) -+ 32` have a cube in their content.
        (
            "x^3 + 48*x + 64 = 0",
            "x = 2*2^(2/3)*((SQRT(5) - 1)^(1/3) - (SQRT(5) + 1)^(1/3))",
        ),
        # A leading coefficient, and a rational `SQRT(D)`.
        ("2*x^3 + 6*x + 3 = 0", "x = 2^(2/3)/2 - 2^(1/3)"),
        # With a square term, the shift follows the cube roots.
        (
            "x^3 + x^2 + 1 = 0",
            "x = -2^(2/3)*((3*SQRT(93) + 29)^(1/3) + (29 - 3*SQRT(93))^(1/3))/6 - 1/3",
        ),
        (
            "2*x^3 - 3*x^2 + 5*x + 7 = 0",
            "x = 3^(1/3)*((SQRT(27273) - 162)^(1/3) - (SQRT(27273) + 162)^(1/3))/6 + 1/2",
        ),
        # A cube after shifting, with one radicand zero.
        ("x^3 + 3*x^2 + 3*x - 1 = 0", "x = 2^(1/3) - 1"),
    ],
    ids=str,
)
def test_each_root_of_a_cubic_with_one_real_root_solves_it(text, real):
    """The real root is pinned, and all three roots are checked to satisfy the equation
    and be fixed points of Simplify; the real one is the only real one."""
    answers = solve(parse(text), EXACT, ("x",))
    assert [answer.text for answer in answers][0] == real
    assert len(answers) == 3
    equation = to_sympy(parse(text), EXACT)
    residual = equation.lhs - equation.rhs
    (x,) = residual.free_symbols
    for answer in answers:
        root = to_sympy(answer.node, EXACT).rhs
        value = complex(residual.subs(x, root).evalf(30))
        assert abs(value) < 1e-20
        assert simplify(answer.node, EXACT).text == answer.text
    assert simplify(parse(f"SOLVE({text}, x, Real)"), EXACT).text == real


def test_a_cubic_factor_is_written_as_the_cubic_is():
    assert sol("(x - 2)*(x^3 + 3*x + 1) = 0")[:2] == [
        "x = 2^(2/3)*((SQRT(5) - 1)^(1/3) - (SQRT(5) + 1)^(1/3))/2",
        "x = 2",
    ]


def _solves(text, answers, samples=({},)):
    """Each answer satisfies the equation at each sample of the parameters
    and is a fixed point of Simplify. There are as many answers as the degree."""
    equation = to_sympy(parse(text), EXACT)
    residual = equation.lhs - equation.rhs
    x = next(symbol for symbol in residual.free_symbols if symbol.name == "x")
    assert len(answers) == sp.degree(residual, x)
    for answer in answers:
        root = to_sympy(answer.node, EXACT).rhs
        for sample in samples:
            named = {
                symbol: value
                for symbol in residual.free_symbols
                for name, value in sample.items()
                if symbol.name == name
            }
            value = complex(residual.subs(x, root).subs(named).evalf(30))
            assert abs(value) < 1e-20
        assert simplify(answer.node, EXACT).text == answer.text


#: Samples of a parameter on both sides of 0, for checking a symbolic root.
_SAMPLES = ({"a": sp.Rational(7, 10)}, {"a": sp.Rational(-13, 10)}, {"a": 3})


@pytest.mark.parametrize(
    ("text", "first"),
    [
        # A positive discriminant with a positive `p`, as no real cubic has.
        ("x^3 + x + #i = 0", "x = -2*SQRT(3)*#i*SIN(pi/6 - ACOS(3*SQRT(3)/2)/3)/3"),
        ("x^3 + x - 3*#i = 0", None),
        ("x^3 + #i*x^2 + 3*x - 3*#i = 0", None),
        # With a negative `p`.
        (
            "x^3 - x + #i = 0",
            "x = -2*SQRT(3)*COS(pi/6 - #i*ASINH(3*SQRT(3)/2)/3)/3",
        ),
        # `(x + #i)^3 = 2*#i`, of which `p` is 0.
        ("x^3 + 3*#i*x^2 - 3*x - 3*#i = 0", None),
        # Here `p` is 0 only once it is multiplied out.
        ("(x + 1 + #i)^3 = 2", None),
        ("(x + 1 - 2*#i)^3 = 2 + #i", None),
        # A discriminant that isn't real.
        ("x^3 + x + 1 + #i = 0", None),
        ("x^3 + x^2 + #i*x + 2 = 0", None),
        # A real cubic factor beside a complex one.
        ("(x - #i)*(x^3 - 3*x + 1) = 0", "x = -2*COS(pi/9)"),
    ],
)
def test_the_roots_of_a_cubic_with_complex_coefficients_solve_it(text, first):
    """Viete's form holds for every cubic whose `p` isn't 0, taken with one square root of
    `-p/3` throughout: for a positive `p`, `SQRT(-3/p)` is minus its reciprocal, and with
    that the form gives the roots of `x^3 + x - #i`."""
    answers = solve(parse(text), EXACT, ("x",))
    if first is not None:
        assert answers[0].text == first
    equation = to_sympy(parse(text), EXACT)
    x = next(iter(equation.free_symbols))
    residual = equation.lhs - equation.rhs
    assert len(answers) == sp.degree(residual, x)
    roots = [to_sympy(answer.node, EXACT).rhs for answer in answers]
    for root in roots:
        assert abs(complex(residual.subs(x, root).evalf(30))) < 1e-20
    values = [complex(root.evalf(30)) for root in roots]
    assert min(abs(u - v) for u, v in itertools.combinations(values, 2)) > 1e-3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1/(x + SQRT(3)*#i) = 2", ["x = 1/2 - SQRT(3)*#i"]),
        ("1/(x + 1 + SQRT(2)*#i) = 2", ["x = -1/2 - SQRT(2)*#i"]),
        ("x/(x + SQRT(2) + #i) = 3", ["x = -3*SQRT(2)/2 - 3*#i/2"]),
        ("1/(x + #i*SQRT(1 + SQRT(2))) = 2", ["x = 1/2 - #i*SQRT(SQRT(2) + 1)"]),
        ("1/(x + SQRT(a)*#i) = 2", ["x = 1/2 - #i*SQRT(a)"]),
        # A factor that takes `COS(pi/9)^2 = (COS(2*pi/9) + 1)/2` to see.
        ("1/(x + SQRT(2)*#i*COS(pi/9)) = 2", ["x = 1/2 - SQRT(2)*#i*COS(pi/9)"]),
        # Over the field of both numbers the common factor takes minutes to find.
        ("1/(x + SQRT(2)*#i + COS(pi/13)) = 2", ["x = -COS(pi/13) + 1/2 - SQRT(2)*#i"]),
        ("SQRT(2)*#i/(x + COS(pi/29)) = 1", ["x = -COS(pi/29) + SQRT(2)*#i"]),
    ],
)
def test_the_conjugate_a_denominator_is_rationalized_with_adds_no_root(text, expected):
    """Simplify writes `1/(x + SQRT(3)*#i)` as `(x - SQRT(3)*#i)/(x^2 + 3)`, and the
    numerator of `(x - SQRT(3)*#i)/(x^2 + 3) - 2` is zero at `x = SQRT(3)*#i` too, where
    the equation as typed isn't true."""
    answers = solve(parse(text), EXACT, ("x",))
    assert [answer.text for answer in answers] == expected
    equation = to_sympy(parse(text), EXACT)
    x = next(symbol for symbol in equation.free_symbols if symbol.name == "x")
    for answer in answers:
        root = to_sympy(answer.node, EXACT).rhs
        residual = (equation.lhs - equation.rhs).subs(x, root)
        for value in (sp.Rational(7, 10), sp.Rational(-13, 10)):
            at = residual.subs({symbol: value for symbol in residual.free_symbols})
            assert abs(complex(at.evalf(30))) < 1e-20


def test_a_cubic_with_a_parameter_is_written_in_two_real_cube_roots_where_signs_allow():
    """`x^3 + p*x + q` with `p` positive has the discriminant `q^2/4 + p^3/27` positive
    and `SQRT(D)` larger than `ABS(q)/2` for every value of a parameter in `q`, so both
    radicands `SQRT(D) +- q/2` are positive and the real root is the difference of
    their real cube roots. The radicands are written as Derive 6 writes them for `x^6
    + x^2 = a` (see below), and the complex pair from the same two roots.

    `x^3 + a*x + 1` has a discriminant of either sign, and is left in sympy's form,
    with the second cube root written through the first."""
    answers = solve(parse("x^3 + x = a"), EXACT, ())
    assert [answer.text for answer in answers] == [
        "x = SQRT(3)*2^(2/3)*((SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3)"
        " - (SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3))/6",
        "x = SQRT(3)*2^(2/3)*((SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3)"
        " - (SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3)"
        " + SQRT(3)*#i*((SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3)"
        " + (SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3)))/12",
        "x = SQRT(3)*2^(2/3)*((SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3)"
        " - (SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3)"
        " - SQRT(3)*#i*((SQRT(27*a^2 + 4) - 3*SQRT(3)*a)^(1/3)"
        " + (SQRT(27*a^2 + 4) + 3*SQRT(3)*a)^(1/3)))/12",
    ]
    _solves("x^3 + x = a", answers, _SAMPLES)
    for text in ("x^3 + x^2 + x = a", "x^3 + 3*x = 2*a + 1", "x^3 - x + a^2 + 1 = 0"):
        answers = solve(parse(text), EXACT, ())
        assert "#i" not in answers[0].text
        _solves(text, answers, _SAMPLES)
    a, x = sp.symbols("a x", real=True)
    assert solving._cardano(sp.Poly(x**3 + a * x + 1, x)) is None


def test_a_polynomial_in_the_square_takes_square_roots_of_a_conjugate_pair_apart():
    """Derive 6 solves `x^6 + x^2 = a` as a cubic in `x^2`: with `u` and `v` the cube
    roots of `SQRT(27*a^2 + 4) -+ 3*SQRT(3)*a`, the real root of the cubic is
    `2^(2/3)*SQRT(3)*(v - u)/6`, its square roots the first two solutions, and the
    complex pair `alpha +- #i*beta` has the square roots `+-A +- #i*B`, with `A` and
    `B` the square roots of `(r +- alpha)/2` and `r` the modulus of the pair:
    `SQRT(u^2 + v^2 + 2^(2/3))` up to the factor outside the cube roots, since `u*v` is
    `2^(2/3)`. Derive 6 writes the imaginary part times `SIGN(u + v)`, the sign of
    `beta`, which the four solutions together don't need: `+-A +- #i*B` are the square
    roots of both members of the pair, whatever the sign of `beta`. The normal form
    of an answer with a variable takes the common factor out of its two parts.
    """
    u = "(SQRT(27*a^2 + 4) - 3*SQRT(3)*a)"
    v = "(SQRT(27*a^2 + 4) + 3*SQRT(3)*a)"
    r = f"SQRT({u}^(2/3) + {v}^(2/3) + 2^(2/3))"
    across = f"SQRT(2*{r} + {u}^(1/3) - {v}^(1/3))"
    up = f"SQRT(2*{r} - {u}^(1/3) + {v}^(1/3))"
    answers = solve(parse("x^6 + x^2 = a"), EXACT, ())
    assert [answer.text for answer in answers] == [
        f"x = -3^(3/4)*2^(5/6)*SQRT({v}^(1/3) - {u}^(1/3))/6",
        f"x = 3^(3/4)*2^(5/6)*SQRT({v}^(1/3) - {u}^(1/3))/6",
        f"x = -3^(3/4)*2^(5/6)*({across} + #i*{up})/12",
        f"x = 3^(3/4)*2^(5/6)*({across} - #i*{up})/12",
        f"x = -3^(3/4)*2^(5/6)*({across} - #i*{up})/12",
        f"x = 3^(3/4)*2^(5/6)*({across} + #i*{up})/12",
    ]
    _solves("x^6 + x^2 = a", answers, _SAMPLES)


def test_a_rational_polynomial_in_the_square_has_a_pair_s_roots_in_radicals():
    """The same with numbers: the square roots of the complex pair of `y^3 + y - 1`
    are radicals, where `roots` would take them in polar form, as a fourth root times
    sines and cosines of half an arctangent. A negative real root of the cubic has
    imaginary square roots, and a quadratic with complex roots has their square roots
    as the cubic's pair has."""
    u, v = "(SQRT(93) - 9)", "(SQRT(93) + 9)"
    r = f"SQRT({v}^(2/3) + 12^(1/3) + {u}^(2/3))"
    across = f"SQRT(2*{r} + {u}^(1/3) - {v}^(1/3))"
    up = f"SQRT(2*{r} + {v}^(1/3) - {u}^(1/3))"
    answers = solve(parse("x^6 + x^2 = 1"), EXACT, ())
    assert [answer.text for answer in answers] == [
        f"x = -SQRT({v}^(1/3) - {u}^(1/3))/18^(1/6)",
        f"x = SQRT({v}^(1/3) - {u}^(1/3))/18^(1/6)",
        f"x = -2592^(1/6)*({across} - #i*{up})/12",
        f"x = -2592^(1/6)*({across} + #i*{up})/12",
        f"x = 2592^(1/6)*({across} + #i*{up})/12",
        f"x = 2592^(1/6)*({across} - #i*{up})/12",
    ]
    _solves("x^6 + x^2 = 1", answers)
    answers = solve(parse("x^6 + x^2 + 1 = 0"), EXACT, ())
    assert answers[2].text == f"x = SQRT({v}^(1/3) - {u}^(1/3))*#i/18^(1/6)"
    _solves("x^6 + x^2 + 1 = 0", answers)
    assert sol("x^4 + 2*x^2 + 3 = 0") == [
        "x = -SQRT(2)*SQRT(SQRT(3) - 1)/2 + SQRT(2)*#i*SQRT(SQRT(3) + 1)/2",
        "x = -SQRT(2)*SQRT(SQRT(3) - 1)/2 - SQRT(2)*#i*SQRT(SQRT(3) + 1)/2",
        "x = SQRT(2)*SQRT(SQRT(3) - 1)/2 + SQRT(2)*#i*SQRT(SQRT(3) + 1)/2",
        "x = SQRT(2)*SQRT(SQRT(3) - 1)/2 - SQRT(2)*#i*SQRT(SQRT(3) + 1)/2",
    ]
    _solves("x^12 + x^4 = 1", solve(parse("x^12 + x^4 = 1"), EXACT, ()))
    for text in ("x^4 + x^2 + a^2 + 1 = 0", "x^6 + x^4 + x^2 = a"):
        answers = solve(parse(text), EXACT, ())
        assert not any("ATAN" in answer.text for answer in answers)
        _solves(text, answers, _SAMPLES)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "x^2 + x + a^2 + 1 = 0",
            [
                "x = -1/2 + #i*SQRT(4*a^2 + 3)/2",
                "x = -1/2 - #i*SQRT(4*a^2 + 3)/2",
            ],
        ),
        # The solver finds `SQRT(1 + 2*#i)`.
        (
            "x^2 = 1 + 2*#i",
            [
                "x = -SQRT(2)*SQRT(SQRT(5) + 1)/2 - SQRT(2)*#i*SQRT(SQRT(5) - 1)/2",
                "x = SQRT(2)*SQRT(SQRT(5) + 1)/2 + SQRT(2)*#i*SQRT(SQRT(5) - 1)/2",
            ],
        ),
        # The solver finds `(-1)^(1/4)*SQRT(ABS(a))`, in which no `#i` stands.
        (
            "x^4 + a^2 = 0",
            [
                "x = -(SQRT(2) + SQRT(2)*#i)*SQRT(ABS(a))/2",
                "x = (SQRT(2) + SQRT(2)*#i)*SQRT(ABS(a))/2",
                "x = -(SQRT(2) - SQRT(2)*#i)*SQRT(ABS(a))/2",
                "x = (SQRT(2) - SQRT(2)*#i)*SQRT(ABS(a))/2",
            ],
        ),
    ],
    ids=str,
)
def test_a_complex_solution_is_written_as_simplify_writes_it(text, expected):
    """By soLve, `SOLVE` and `SOLUTIONS` alike, and under a condition too."""
    answers = solve(parse(text), EXACT, ("x",))
    assert [answer.text for answer in answers] == expected
    _solves(text, answers, _SAMPLES)
    values = ", ".join(answer.removeprefix("x = ") for answer in expected)
    assert simp(f"SOLVE({text}, x)") == " OR ".join(expected)
    assert simp(f"SOLUTIONS({text}, x)") == f"[{values}]"
    assert simp(f"SOLVE({text} AND b = c, x)") == f"({' OR '.join(expected)}) AND b = c"


def test_a_polynomial_is_solved_factor_by_factor_where_one_factor_is_not():
    """A factor whose roots have no radicals stays as its equation beside the roots of
    the others, rather than the whole equation coming back unsolved."""
    assert sol("(x - 1)*(x^5 + x + 3) = 0") == ["x = 1", "x^5 + x = -3"]
    # Multiplied out, with a parameter.
    answers = sol("x^7 + x^6 + x^5 + x^3 + (a + 1)*x^2 + (a + 1)*x + a = 0")
    assert len(answers) == 3 and answers[2] == "x^5 + x + a = 0"


def test_the_order_of_several_solutions_is_ours_and_not_the_originals():
    """Reals ascending, then complex ones. Derive's order is an artifact of its solver
    (`2, 3` for `x^2 - 5*x + 6` but `2, -2` for `x^2 - 4`), so there is no rule to
    follow, and a consistent one is better."""
    assert sol("x^2 - 5*x + 6 = 0") == ["x = 2", "x = 3"]
    assert sol("x^2 - 4") == ["x = -2", "x = 2"]


def test_complex_solutions_go_along_the_real_axis():
    """Complex solutions are ordered by their real part, then by the size of their
    imaginary part, keeping conjugate pairs together with the positive imaginary part
    first."""
    assert sol("x^4 = -4") == ["x = -1 + #i", "x = -1 - #i", "x = 1 + #i", "x = 1 - #i"]
    assert sol("(x^2 - 2*x + 2)*(x^2 - 2*x + 5)") == [
        "x = 1 + #i",
        "x = 1 - #i",
        "x = 1 + 2*#i",
        "x = 1 - 2*#i",
    ]
    assert sol("x^4 = 16") == ["x = -2", "x = 2", "x = 2*#i", "x = -2*#i"]


def test_a_binomial_is_solved_as_one_real_root_times_the_roots_of_unity():
    """The real root appears once per solution, as a factor, not once per term."""
    answers = sol("x^100 = 12")
    assert len(answers) == 100
    assert answers[:2] == ["x = -12^(1/100)", "x = 12^(1/100)"]
    assert answers[-2:] == [
        "x = 12^(1/100)*(COS(pi/50) + #i*SIN(pi/50))",
        "x = 12^(1/100)*(COS(pi/50) - #i*SIN(pi/50))",
    ]
    assert sol("2*x^3 + 5 = 0") == [
        "x = -20^(1/3)/2",
        "x = 20^(1/3)*(1 + SQRT(3)*#i)/4",
        "x = 20^(1/3)*(1 - SQRT(3)*#i)/4",
    ]


# -- periodic equations -------------------------------------------------------
#
# A periodic equation is solved by its families of solutions, each written with an
# arbitrary integer `@n1` that the alternatives of the answer share, as the TI-Nspire
# writes them with its bold n1. Derive 6.10 lists three members of each family near the
# origin instead; its help calls that a sample, since it can't write the whole family.


def test_a_periodic_equation_is_solved_by_its_families():
    assert sol("SIN(x) = 1/2") == ["x = 2*pi*@n1 + pi/6", "x = 2*pi*@n1 + 5*pi/6"]
    assert sol("SIN(x) = 0") == ["x = pi*@n1"]
    assert sol("COS(x) = 1/2") == ["x = 2*pi*@n1 - pi/3", "x = 2*pi*@n1 + pi/3"]


#: The families are written with the principal values Derive writes their members with,
#: brought within half a step of zero, and families that make up one of a shorter step
#: are that family. SOLVE writes them in the order of SOLUTIONS, which is the order of
#: their offsets.
PERIODIC_FAMILIES = [
    ("SOLVE(SIN(x) = 0, x)", "x = pi*@n1"),
    ("SOLVE(SIN(x) = 1/2, x)", "x = 2*pi*@n1 + pi/6 OR x = 2*pi*@n1 + 5*pi/6"),
    ("SOLVE(SIN(x) = -1/2, x)", "x = 2*pi*@n1 - 5*pi/6 OR x = 2*pi*@n1 - pi/6"),
    # `ASIN(1)` and `pi - ASIN(1)` are one family.
    ("SOLVE(SIN(x) = 1, x)", "x = 2*pi*@n1 + pi/2"),
    ("SOLVE(SIN(x) = -1, x)", "x = 2*pi*@n1 - pi/2"),
    ("SOLVE(SIN(x) = SQRT(2)/2, x)", "x = 2*pi*@n1 + pi/4 OR x = 2*pi*@n1 + 3*pi/4"),
    ("SOLVE(SIN(2*x) = 1, x)", "x = pi*@n1 + pi/4"),
    ("SOLVE(SIN(x) = a, x)", "x = ASIN(a) + 2*pi*@n1 OR x = -ASIN(a) + 2*pi*@n1 + pi"),
    (
        "SOLVE(SIN(x) = 2, x)",
        "x = 2*pi*@n1 + pi/2 + #i*LN(SQRT(3) + 2)"
        " OR x = 2*pi*@n1 + pi/2 - #i*LN(SQRT(3) + 2)",
    ),
    ("SOLVE(COS(x) = 0, x)", "x = pi*@n1 + pi/2"),
    ("SOLVE(COS(x) = 1/2, x)", "x = 2*pi*@n1 - pi/3 OR x = 2*pi*@n1 + pi/3"),
    ("SOLVE(COS(x) = 1, x)", "x = 2*pi*@n1"),
    ("SOLVE(COS(x) = -1, x)", "x = 2*pi*@n1 + pi"),
    ("SOLVE(COS(x) = a, x)", "x = 2*pi*@n1 - ACOS(a) OR x = ACOS(a) + 2*pi*@n1"),
    ("SOLVE(COS(2*x) = 0, x)", "x = pi*@n1/2 + pi/4"),
    ("SOLVE(TAN(x) = 1, x)", "x = pi*@n1 + pi/4"),
    ("SOLVE(TAN(x) = 0, x)", "x = pi*@n1"),
    ("SOLVE(TAN(x) = a, x)", "x = ATAN(a) + pi*@n1"),
    ("SOLVE(#e^a = 2, a)", "a = LN(2) + 2*#i*pi*@n1"),
    ("SOLVE(#e^x = -1, x)", "x = #i*(2*pi*@n1 + pi)"),
    # The families of the shifted angle, each with the member its principal value
    # gives, though `1 - 7*pi/6` is nearer the origin than `5*pi/6 + 1`.
    (
        "SOLVE(SIN(x - 1) = 1/2, x)",
        "x = 2*pi*@n1 + pi/6 + 1 OR x = 2*pi*@n1 + 5*pi/6 + 1",
    ),
    # A polynomial in SIN: the families of each of its roots, `pi/6` and `5*pi/6` for
    # `1/2`, `7*pi/6` and `-pi/6` for `-1/2`, which make two with a step of `pi`.
    ("SOLVE(SIN(x)^2 = 1/4, x)", "x = pi*@n1 - pi/6 OR x = pi*@n1 + pi/6"),
    # The families of the factors, `n*pi` and `pi/2 + n*pi`, make one. Derive lists
    # three members of each factor's.
    ("SOLVE(SIN(x)*COS(x) = 0, x)", "x = pi*@n1/2"),
    # Solved as `TAN(x) = 1`.
    ("SOLVE(SIN(x) = COS(x), x)", "x = pi*@n1 + pi/4"),
    ("SOLVE(2^x = 3, x)", "x = LN(3)/LN(2) + 2*#i*pi*@n1/LN(2)"),
    ("SOLUTIONS(SIN(x) = 1/2, x)", "[2*pi*@n1 + pi/6, 2*pi*@n1 + 5*pi/6]"),
    # The rule on other values and functions.
    ("SOLUTIONS(TAN(x) = 1/3, x)", "[pi*@n1 + ATAN(1/3)]"),
    ("SOLVE(SEC(x) = 2, x)", "x = 2*pi*@n1 - pi/3 OR x = 2*pi*@n1 + pi/3"),
    ("SOLVE(SIN(3*x) = 0, x)", "x = pi*@n1/3"),
    ("SOLVE(TAN(x) = #i, x)", "false"),
    ("SOLVE(COT(x) = 1, x)", "x = pi*@n1 + pi/4"),
    ("SOLVE(#e^y = x, y)", "y = LN(x) + 2*#i*pi*@n1"),
    ("SOLVE(x + #e^(-y) = 0, y)", "y = -LN(-x) + 2*#i*pi*@n1"),
    ("SOLVE(#e^(-x) = 2, x)", "x = -LN(2) + 2*#i*pi*@n1"),
    # A sine and a cosine of one angle beside a constant are one sine.
    ("SOLVE(SIN(x) + COS(x) = 1, x)", "x = 2*pi*@n1 OR x = 2*pi*@n1 + pi/2"),
    ("SOLVE(SIN(x) - COS(x) = 1, x)", "x = 2*pi*@n1 + pi/2 OR x = 2*pi*@n1 + pi"),
    ("SOLVE(SIN(2*x) + COS(2*x) = 1, x)", "x = pi*@n1 OR x = pi*@n1 + pi/4"),
    ("SOLVE(3*SIN(x) + 4*COS(x) = 5, x)", "x = 2*pi*@n1 + pi/2 - ATAN(4/3)"),
    # A coefficient that is a parameter divides the families.
    (
        "SOLVE(SIN(k*x) = 1/2, x)",
        "x = 2*pi*@n1/k + pi/(6*k) OR x = 2*pi*@n1/k + 5*pi/(6*k)",
    ),
    ("SOLVE(TAN(k*x) = 1, x)", "x = pi*@n1/k + pi/(4*k)"),
    ("SOLVE(SIN(x/k) = 1/2, x)", "x = 2*pi*@n1*k + pi*k/6 OR x = 2*pi*@n1*k + 5*pi*k/6"),
    # The member where the divisor vanishes is left out, and `inf` is no value.
    ("SOLVE(SIN(x)/x = 0, x)", "x = IF(@n1 /= 0, pi*@n1)"),
]


@pytest.mark.parametrize(("text", "expected"), PERIODIC_FAMILIES, ids=str)
def test_a_periodic_equation_is_written_as_its_families(text, expected):
    assert simp(text) == expected


#: Derive 6.10 lists three members of each family of these, where it solves them.
PERIODIC_SYSTEMS = [
    (
        "SOLVE([y = SIN(x), y = COS(x)], [x, y])",
        "[x = 2*pi*@n1 - 3*pi/4 AND y = -SQRT(2)/2,"
        " x = 2*pi*@n1 + pi/4 AND y = SQRT(2)/2]",
    ),
    ("SOLVE([TAN(x) = 1, y = x], [x, y])", "[x = pi*@n1 + pi/4 AND y = pi*@n1 + pi/4]"),
    (
        "SOLVE([SIN(x)^2 = 1/4, y = 1], [x, y])",
        "[x = pi*@n1 - pi/6 AND y = 1, x = pi*@n1 + pi/6 AND y = 1]",
    ),
    (
        "SOLVE([SIN(x) = 1/2, y = x], [x, y])",
        "[x = 2*pi*@n1 + pi/6 AND y = 2*pi*@n1 + pi/6,"
        " x = 2*pi*@n1 + 5*pi/6 AND y = 2*pi*@n1 + 5*pi/6]",
    ),
    ("SOLVE([COS(x) = 0, y = 1], [x, y])", "[x = pi*@n1 + pi/2 AND y = 1]"),
    (
        "SOLVE([#e^x = 2, y = x], [x, y])",
        "[x = LN(2) + 2*#i*pi*@n1 AND y = LN(2) + 2*#i*pi*@n1]",
    ),
    # Derive leaves this unsolved. Here the two unknowns vary independently, each with
    # an arbitrary integer of its own.
    ("SOLVE([SIN(x) = 0, COS(y) = 1], [x, y])", "[x = pi*@n1 AND y = 2*pi*@n2]"),
    (
        "SOLUTIONS([COS(x) = 1/2, y = 2*x], [x, y])",
        "[[2*pi*@n1 - pi/3, 4*pi*@n1 - 2*pi/3], [2*pi*@n1 + pi/3, 4*pi*@n1 + 2*pi/3]]",
    ),
]


@pytest.mark.parametrize(("text", "expected"), PERIODIC_SYSTEMS, ids=str)
def test_a_periodic_system_has_the_families_of_its_solutions(text, expected):
    assert simp(text) == expected


#: An equation Lambert W solves has in a system the solutions it has alone (see
#: `LAMBERT`): the real members, then a family for every branch of W.
LAMBERT_SYSTEMS = [
    (
        "SOLVE([x*EXP(x) = 1, y = x], [x, y])",
        "[x = LAMBERTW(1) AND y = LAMBERTW(1),"
        " x = LAMBERTW(1, @n1) AND y = LAMBERTW(1, @n1)]",
    ),
    # No member is real.
    (
        "SOLVE([x*EXP(x) = -1, y = x], [x, y])",
        "[x = LAMBERTW(-1, @n1) AND y = LAMBERTW(-1, @n1)]",
    ),
    (
        "SOLVE([y = 2*x + 1, x*EXP(x) = -1], [x, y])",
        "[x = LAMBERTW(-1, @n1) AND y = 2*LAMBERTW(-1, @n1) + 1]",
    ),
    (
        "SOLVE([x*EXP(x) = y, y = 1], [x, y])",
        "[x = LAMBERTW(1) AND y = 1, x = LAMBERTW(1, @n1) AND y = 1]",
    ),
    (
        "SOLVE([x*EXP(x) = a, y = x], [x, y])",
        "[x = LAMBERTW(a, @n1) AND y = LAMBERTW(a, @n1)]",
    ),
    (
        "SOLVE([x*EXP(x) = 1, y*EXP(y) = 1], [x, y])",
        "[x = LAMBERTW(1) AND y = LAMBERTW(1), x = LAMBERTW(1) AND y = LAMBERTW(1, @n2),"
        " x = LAMBERTW(1, @n1) AND y = LAMBERTW(1), x = LAMBERTW(1, @n1) AND y ="
        " LAMBERTW(1, @n2)]",
    ),
    (
        "SOLVE([x*EXP(x) = 1, y = x], [x, y], Real)",
        "[x = LAMBERTW(1) AND y = LAMBERTW(1)]",
    ),
    ("SOLVE([x*EXP(x) = -1, y = x], [x, y], Real)", "[]"),
    (
        "SOLVE([x*EXP(x^2) = -1, y = 2*x], [x, y])",
        "[x = -SQRT(2)*SQRT(LAMBERTW(2))/2 AND y = -SQRT(2)*SQRT(LAMBERTW(2)),"
        " x = -#e^(-LAMBERTW(2, @n1)/2) AND y = -2*#e^(-LAMBERTW(2, @n1)/2)]",
    ),
    # Both real branches, each where it is real, as `x*#e^x = a` alone has them.
    (
        "SOLVE([x*EXP(x) = a, y = x], [x, y], Real)",
        "[x = IF(-#e^(-1) <= a < 0, LAMBERTW(a, -1))"
        " AND y = IF(-#e^(-1) <= a < 0, LAMBERTW(a, -1)),"
        " x = IF(a >= -#e^(-1), LAMBERTW(a)) AND y = IF(a >= -#e^(-1), LAMBERTW(a))]",
    ),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_SYSTEMS, ids=str)
def test_a_lambert_equation_in_a_system_is_solved_on_every_branch(text, expected):
    assert simp(text) == expected


def test_a_root_at_a_rational_angle_is_written_as_that_angle():
    """Sympy gives four of these as arctangents of nested radicals, such as
    `ATAN(SQRT(2)*(SQRT(5) - 1)/(2*SQRT(SQRT(5) + 5)))`, which Simplify writes as the
    `pi/10` it is. Sympy gives six families with the equation's period `2*pi`, of which
    five make one with a step of `2*pi/5`. Derive 6.10 gives `x = -3*pi/10 OR x = pi/10
    OR x = -5*pi/2 OR x = 3*pi/2 OR x = -pi/2 OR x = pi/2`: three members of each of
    the same two families."""
    assert sol("SIN(2*x) = COS(3*x)") == [
        "x = 2*pi*@n1 - pi/2",
        "x = 2*pi*@n1/5 + pi/10",
    ]
    assert sol("COS(2*x) = SIN(3*x)") == ["x = 2*pi*@n1/5 + pi/10"]
    assert sol("TAN(x) = SQRT(6) - SQRT(3) + SQRT(2) - 2") == ["x = pi*@n1 + pi/24"]
    assert simp("SOLVE([y = TAN(x), y = 2 - SQRT(3)], [x, y])") == (
        "[x = pi*@n1 + pi/12 AND y = 2 - SQRT(3)]"
    )


def test_a_family_shared_by_two_others_adds_no_solution():
    """Sympy also lists where the two families of `COS(t) = c` meet, which are members
    of both."""
    text = "SOLUTIONS(x = (a^2 - r^2)*COS(t)/(2*(a*COS(t) - r)), t)"
    assert simp(text) == (
        "[2*pi*@n1 - ACOS(2*r*x/(2*a*x - a^2 + r^2)),"
        " ACOS(2*r*x/(2*a*x - a^2 + r^2)) + 2*pi*@n1]"
    )


#: The arbitrary integer is an integer wherever it appears, without a declaration, as a
#: variable declared `n :epsilon Integer` is.
ARBITRARY_INTEGERS = [
    ("SIN(pi*@n1)", "0"),
    ("SIN(ASIN(a) + 2*@n1*pi)", "a"),
    ("TAN(ATAN(a) + @n1*pi)", "a"),
    ("#e^(2*@n1*pi*#i)", "1"),
    ("COS(pi*@n3)^2", "1"),
    ("(-1)^(2*@n1)", "1"),
    # It is a variable like any other.
    ("SUBST(pi/6 + 2*pi*@n1, @n1, 2)", "25*pi/6"),
    ("VECTOR(pi/6 + 2*pi*@n1, @n1, -1, 1)", "[-11*pi/6, pi/6, 13*pi/6]"),
    ("DIF(pi*@n1^2, @n1)", "2*pi*@n1"),
]


@pytest.mark.parametrize(("text", "expected"), ARBITRARY_INTEGERS, ids=str)
def test_an_arbitrary_integer_is_an_integer(text, expected):
    assert simp(text) == expected


def test_a_declared_arbitrary_integer_is_what_it_is_declared():
    name, domain = domain_of_node(parse("@n1 :epsilon Real"))
    context = Context(domains={name: domain})
    assert simp("SIN(pi*@n1)", context) == "SIN(pi*@n1)"


#: Families of one answer that make up one of a shorter step are that one, and a single
#: solution that is a member of a family is in it, whether they come from the factors
#: of one equation or from the disjuncts of a disjunction.
MERGED_FAMILIES = [
    ("SOLVE(SIN(x) = 0 OR COS(x) = 0, x)", "x = pi*@n1/2"),
    ("SOLUTIONS(SIN(x) = 0 OR COS(x) = 0, x)", "[pi*@n1/2]"),
    ("SOLVE(x*SIN(x) = 0, x)", "x = pi*@n1"),
    # Sympy finds 0 alone here.
    ("SOLVE(x*TAN(x) = 0, x)", "x = pi*@n1"),
    ("SOLVE(SIN(x) = 0 OR x = 2*pi, x)", "x = pi*@n1"),
    ("SOLVE((x - 1/2)*SIN(x) = 0, x)", "x = pi*@n1 OR x = 1/2"),
    ("SOLVE(COS(x)^2 - COS(x) = 0, x)", "x = 2*pi*@n1 OR x = pi*@n1 + pi/2"),
    # Multiples of `pi/4` or `pi/6`: those of `pi/6`, and the odd multiples of `pi/4`.
    ("SOLVE(SIN(4*x) = 0 OR SIN(6*x) = 0, x)", "x = pi*@n1/6 OR x = pi*@n1/2 + pi/4"),
    # Families of different answers are not merged: each has its own integer.
    (
        "[SOLVE(SIN(x) = 0, x), SOLVE(COS(x) = 0, x)]",
        "[x = pi*@n1, x = pi*@n2 + pi/2]",
    ),
]


@pytest.mark.parametrize(("text", "expected"), MERGED_FAMILIES, ids=str)
def test_families_that_make_up_one_are_merged(text, expected):
    assert simp(text) == expected


#: A family is written only where the equation is defined at every member: one on which
#: a pole lies throughout is no solution, and one that meets a pole at some members is
#: written less them (see `test_an_exclusion_from_a_solution_family_is_its_condition`).
DEFINED_FAMILIES = [
    # `COS(x) = 0` is where `TAN(x)` has its poles.
    ("SOLVE(TAN(x)*COS(x) = 0, x)", "x = pi*@n1"),
    ("SOLVE(1/COS(x) = 2, x)", "x = 2*pi*@n1 - pi/3 OR x = 2*pi*@n1 + pi/3"),
    ("SOLVE(COT(x)*SIN(x) = 0, x)", "x = pi*@n1 + pi/2"),
    ("SOLVE(TAN(x)/(x - 2) = 0, x)", "x = pi*@n1"),
]


@pytest.mark.parametrize(("text", "expected"), DEFINED_FAMILIES, ids=str)
def test_a_family_is_where_the_equation_is_defined(text, expected):
    assert simp(text) == expected


def test_the_value_of_a_function_of_a_value_is_solved_by_that_value():
    """`SIN(x) = SIN(y)` holds exactly where `x` is `y` or `pi - y` up to whole turns,
    for every `y`, where `ASIN(SIN(y))` is `y` only between `-pi/2` and `pi/2`."""
    assert simp("SOLVE(SIN(x) = SIN(y), x)") == (
        "x = y + 2*pi*@n1 OR x = -y + 2*pi*@n1 + pi"
    )
    assert simp("SOLVE(COS(x) = COS(y), x)") == "x = 2*pi*@n1 - y OR x = y + 2*pi*@n1"
    assert simp("SOLVE(TAN(x) = TAN(y), x)") == "x = y + pi*@n1"


#: A family that is the integers themselves, its offset 0 and its step 1.
UNIT_FAMILIES = [
    ("SOLVE(SIN(pi*x) = 0, x)", "x = @n1"),
    ("SOLUTIONS(SIN(pi*x) = 0, x)", "[@n1]"),
    ("SOLVE(TAN(pi*x) = 0, x)", "x = @n1"),
    ("SOLVE(#e^(2*pi*#i*x) = 1, x)", "x = @n1"),
    ("SOLVE(SIN(pi*(x - 1)) = 0, x)", "x = @n1"),
    ("SOLVE([SIN(pi*x) = 0, y = x], [x, y])", "[x = @n1 AND y = @n1]"),
    ("SOLVE(SIN(pi*x) = 0 OR x = 1/2, x)", "x = @n1 OR x = 1/2"),
]


@pytest.mark.parametrize(("text", "expected"), UNIT_FAMILIES, ids=str)
def test_a_family_may_be_the_integers(text, expected):
    assert simp(text) == expected


def test_a_real_solve_keeps_the_real_members_of_a_family():
    """A family with a real step is real or not as its offset is. One with an
    imaginary step has at most one real member: the one whose imaginary parts cancel,
    or, for a principal logarithm, the member at 0, every other one having a nonzero
    imaginary part whatever the parameters are. That member is real where its
    parameter allows, which the answer states: Derive 6.1 answers `SOLVE(#e^x = a, x,
    Real)` with `x = LN(a)`, which for `a <= 0` is no real solution."""
    assert simp("SOLVE(#e^x = a, x, Real)") == "x = IF(a > 0, LN(a))"
    assert simp("SOLVE(2^x = a, x, Real)") == "x = IF(a > 0, LN(a)/LN(2))"
    assert simp("SOLVE(#e^(2*x) = a, x, Real)") == "x = IF(a > 0, LN(a)/2)"
    assert simp("SOLVE(COSH(x) = a, x, Real)") == (
        "x = IF(a >= 1, LN(a - SQRT(a^2 - 1))) OR x = IF(a >= 1, LN(SQRT(a^2 - 1) + a))"
    )
    assert simp("SOLVE(#e^(#i*x) = 1, x, Real)") == "x = 2*pi*@n1"
    assert simp("SOLVE(SIN(x) = 1/2, x, Real)") == (
        "x = 2*pi*@n1 + pi/6 OR x = 2*pi*@n1 + 5*pi/6"
    )
    assert simp("SOLVE(SIN(x) = 2, x, Real)") == "false"
    assert simp("SOLVE(#e^x = 2, x, Real)") == "x = LN(2)"
    assert simp("SOLVE(#e^x = -1, x, Real)") == "false"
    assert simp("SOLVE([SIN(x) = y, y = 1/2], [x, y], Real)") == (
        "[x = 2*pi*@n1 + pi/6 AND y = 1/2, x = 2*pi*@n1 + 5*pi/6 AND y = 1/2]"
    )


def test_the_solutions_put_into_another_equation_keep_their_integer():
    assert simp("SOLVE([SIN(x) = y, y = 1/2], [x, y])") == (
        "[x = 2*pi*@n1 + pi/6 AND y = 1/2, x = 2*pi*@n1 + 5*pi/6 AND y = 1/2]"
    )
    assert simp("SOLVE([TAN(x) = 1, SIN(y) = 0], [x, y])") == (
        "[x = pi*@n1 + pi/4 AND y = pi*@n2]"
    )


#: Where a family can't be stated exactly, the members near the origin are listed, as
#: Derive lists them for every periodic equation.
SAMPLED_FAMILIES = [
    # Over the reals in ABS: sympy lists one period's solutions.
    ("SOLVE(ABS(SIN(x)) = 1/2, x)", "x = -5*pi/6 OR x = -pi/6 OR x = pi/6 OR x = 5*pi/6"),
    # A MOD is a family of its own kind, of which Derive's three members are listed.
    ("SOLUTIONS(MOD(8*77 + z, 31) + 65 = 65, z)", "[-58, -27, 4]"),
]


@pytest.mark.parametrize(("text", "expected"), SAMPLED_FAMILIES, ids=str)
def test_a_family_that_cant_be_stated_exactly_is_sampled(text, expected):
    assert simp(text) == expected


def test_an_infinite_side_is_no_value_reached_at_a_pole():
    """An equation with an infinite or undefined side has no solution, though the other
    side has a pole: a pole is no point where a function takes a value."""
    assert simp("SOLVE(TAN(2*a) = 4*SQRT(3)/0, a)") == "false"
    assert simp("SOLVE(1/(x^2 + 1) = 1/0, x)") == "false"
    assert simp("SOLVE(x = 1/0, x)") == "false"


@pytest.mark.parametrize(
    ("text", "variables", "expected"),
    [
        ("TAN(2*a) = 1/0", ("a",), "false"),
        ("TAN(2*a) = 4*SQRT(3)/0", ("a",), "false"),
        ("TAN(2*a) = inf", ("a",), "false"),
        ("1/x = 1/0", ("x",), "false"),
        ("x^2 = inf", ("x",), "false"),
        ("LN(x) = -inf", ("x",), "false"),
        ("TAN(x) = 1/0 OR x = 1", ("x",), "x = 1"),
        ("[TAN(x) = 1/0, y = 1]", ("x", "y"), "[]"),
    ],
    ids=str,
)
def test_the_command_finds_no_solution_where_a_side_is_infinite(
    text, variables, expected
):
    """soLve answers an equation with an infinite side as SOLVE does: the other side
    has no value at its poles, so nothing solves it."""
    entries = sol(text, variables)
    argument = variables[0] if len(variables) == 1 else f"[{', '.join(variables)}]"
    assert simp(f"SOLVE({text}, {argument})") == expected
    assert entries == ([] if expected in ("false", "[]") else [expected])


def test_a_solution_not_known_to_be_inside_the_bounds_is_kept_under_that_condition():
    assert simp("SOLVE(x^2 = 4, x, 0, 3)") == "x = 2"
    assert simp("SOLVE(x^2 = -4, x, 0, 3)") == "false"
    assert simp("SOLVE(x^2 = a, x, 1, 2)") == (
        "x = SQRT(a) AND 1 <= SQRT(a) AND SQRT(a) <= 2"
    )


def test_a_solution_angle_is_shown_in_whatever_unit_the_angle_setting_says():
    # A multiple of an arbitrary integer is written in degrees as any variable's is.
    assert sol("SIN(x) = 1/2", context=DEGREES) == [
        "x = @n1*360 DEG + 30 DEG",
        "x = @n1*360 DEG + 150 DEG",
    ]
    assert sol("SIN(x) = a", context=DEGREES) == [
        "x = ASIN(a) + @n1*360 DEG",
        "x = -ASIN(a) + @n1*360 DEG + 180 DEG",
    ]
    assert simp("SOLVE(TAN(a) = 1, a, Real)", DEGREES) == "a = @n1*180 DEG + 45 DEG"


# -- equations that Lambert W solves -------------------------------------------------
#
# An equation that comes to `(x + c)^p*#e^(d*x) = k` is `y^q*#e^(r*y) = m` in `y = x + c`,
# which holds where `r*y/q` is W at `r*s/q` for a `q`th root `s` of `m`, on any branch:
# a family of solutions for each root, written with the branch as the answer's arbitrary
# integer (see `solving._lambert`). With `y^n` in the exponential, `n*r*y^n/q` is a value
# `w` of W at `n*r*s^n/q`, and the equation gives `y = s*#e^(-w/n)`, one solution for
# each value. Sympy's solve gives W on the real branches only, and
# of the roots the principal one only. The real members of the families come first,
# though each is one of their members, since they are numbers approX can give, and W on
# the branch `@n1` is none; the solutions of `SOLVE(u, x, Real)` are those members alone.

LAMBERT = [
    (
        "2^x = x^6",
        [
            "x = -6*LAMBERTW(LN(2)/6)/LN(2)",
            "x = -6*LAMBERTW(-LN(2)/6)/LN(2)",
            "x = -6*LAMBERTW(-LN(2)/6, -1)/LN(2)",
            "x = -6*LAMBERTW(-LN(2)/12 - SQRT(3)*#i*LN(2)/12, @n1)/LN(2)",
            "x = -6*LAMBERTW(-LN(2)/12 + SQRT(3)*#i*LN(2)/12, @n1)/LN(2)",
            "x = -6*LAMBERTW(LN(2)/12 - SQRT(3)*#i*LN(2)/12, @n1)/LN(2)",
            "x = -6*LAMBERTW(LN(2)/12 + SQRT(3)*#i*LN(2)/12, @n1)/LN(2)",
            "x = -6*LAMBERTW(-LN(2)/6, @n1)/LN(2)",
            "x = -6*LAMBERTW(LN(2)/6, @n1)/LN(2)",
        ],
    ),
    # No real member.
    ("#e^x = x", ["x = -LAMBERTW(-1, @n1)"]),
    (
        "x^3 = #e^x",
        [
            "x = -3*LAMBERTW(-1/3)",
            "x = -3*LAMBERTW(-1/3, -1)",
            "x = -3*LAMBERTW(-1/3, @n1)",
            "x = -3*LAMBERTW(1/6 - SQRT(3)*#i/6, @n1)",
            "x = -3*LAMBERTW(1/6 + SQRT(3)*#i/6, @n1)",
        ],
    ),
    (
        "(x + 1)*#e^(3*x) = 7",
        ["x = LAMBERTW(21*#e^3)/3 - 1", "x = LAMBERTW(21*#e^3, @n1)/3 - 1"],
    ),
    ("x*2^x = 5", ["x = LAMBERTW(5*LN(2))/LN(2)", "x = LAMBERTW(5*LN(2), @n1)/LN(2)"]),
    # `4^x` and `2^x` are powers of one exponential.
    (
        "x*4^x = 3*2^x",
        ["x = LAMBERTW(3*LN(2))/LN(2)", "x = LAMBERTW(3*LN(2), @n1)/LN(2)"],
    ),
    # No real member: W's real argument is below `-#e^(-1)`.
    (
        "(x - 1)^3 = #e^(2*x)",
        [
            "x = 1 - 3*LAMBERTW(#e^(2/3)/3 - SQRT(3)*#i*#e^(2/3)/3, @n1)/2",
            "x = 1 - 3*LAMBERTW(#e^(2/3)/3 + SQRT(3)*#i*#e^(2/3)/3, @n1)/2",
            "x = 1 - 3*LAMBERTW(-2*#e^(2/3)/3, @n1)/2",
        ],
    ),
    # A negative power: `x^2*2^x = 1`, where `x = 0` is no solution. Two of its real
    # members are proved the integers they are.
    (
        "x^(-2) = 2^x",
        [
            "x = -4",
            "x = -2",
            "x = 2*LAMBERTW(LN(2)/2)/LN(2)",
            "x = 2*LAMBERTW(-LN(2)/2, @n1)/LN(2)",
            "x = 2*LAMBERTW(LN(2)/2, @n1)/LN(2)",
        ],
    ),
    # Both sides vanish at 0, whatever the exponential is.
    ("x^2*#e^x = x", ["x = 0", "x = LAMBERTW(1)", "x = LAMBERTW(1, @n1)"]),
    (
        "(x*#e^x - 1)*(x^2 - 4) = 0",
        ["x = -2", "x = LAMBERTW(1)", "x = 2", "x = LAMBERTW(1, @n1)"],
    ),
    (
        "x^2*#e^(2*x) = 1",
        ["x = LAMBERTW(1)", "x = LAMBERTW(-1, @n1)", "x = LAMBERTW(1, @n1)"],
    ),
    # The roots of unity are written as those of `x^5 = 1` are.
    (
        "x^5 = 2^x",
        [
            "x = -5*LAMBERTW(-LN(2)/5)/LN(2)",
            "x = -5*LAMBERTW(-LN(2)/5, -1)/LN(2)",
            "x = -5*LAMBERTW(LN(2)/20 - SQRT(5)*LN(2)/20"
            " - SQRT(2)*#i*SQRT(SQRT(5) + 5)*LN(2)/20, @n1)/LN(2)",
            "x = -5*LAMBERTW(LN(2)/20 - SQRT(5)*LN(2)/20"
            " + SQRT(2)*#i*SQRT(SQRT(5) + 5)*LN(2)/20, @n1)/LN(2)",
            "x = -5*LAMBERTW(SQRT(5)*LN(2)/20 + LN(2)/20"
            " - SQRT(2)*#i*SQRT(5 - SQRT(5))*LN(2)/20, @n1)/LN(2)",
            "x = -5*LAMBERTW(SQRT(5)*LN(2)/20 + LN(2)/20"
            " + SQRT(2)*#i*SQRT(5 - SQRT(5))*LN(2)/20, @n1)/LN(2)",
            "x = -5*LAMBERTW(-LN(2)/5, @n1)/LN(2)",
        ],
    ),
    # The double root 0 is the member of the family on the branches 0 and -1.
    ("#e^x = x + 1", ["x = 0", "x = -LAMBERTW(-#e^(-1), @n1) - 1"]),
    # The roots of `#i`, and of the square of a parameter, are written out.
    (
        "x^3*#e^x = #i",
        [
            "x = 3*LAMBERTW(-#i/3, @n1)",
            "x = 3*LAMBERTW(-SQRT(3)/6 + #i/6, @n1)",
            "x = 3*LAMBERTW(SQRT(3)/6 + #i/6, @n1)",
        ],
    ),
    (
        "x^2*#e^x = a^2",
        ["x = 2*LAMBERTW(-a/2, @n1)", "x = 2*LAMBERTW(a/2, @n1)"],
    ),
    # An exponential of a power.
    (
        "x*EXP(x^2) = 1",
        ["x = SQRT(2)*SQRT(LAMBERTW(2))/2", "x = #e^(-LAMBERTW(2, @n1)/2)"],
    ),
    (
        "x^2*EXP(x^2) = 1",
        [
            "x = -SQRT(LAMBERTW(1))",
            "x = SQRT(LAMBERTW(1))",
            "x = -#e^(-LAMBERTW(1, @n1)/2)",
            "x = #e^(-LAMBERTW(1, @n1)/2)",
        ],
    ),
    # Each root of the constant has its own argument of W.
    (
        "x^3*EXP(x^2) = -1",
        [
            "x = -SQRT(6)*SQRT(LAMBERTW(2/3))/2",
            "x = (1 - SQRT(3)*#i)*#e^(-LAMBERTW(-1/3 - SQRT(3)*#i/3, @n1)/2)/2",
            "x = (1 + SQRT(3)*#i)*#e^(-LAMBERTW(-1/3 + SQRT(3)*#i/3, @n1)/2)/2",
            "x = -#e^(-LAMBERTW(2/3, @n1)/2)",
        ],
    ),
    # No real member, a non-real constant and a parameter.
    ("x*EXP(-x^2) = 1", ["x = #e^(-LAMBERTW(-2, @n1)/2)"]),
    ("x*EXP(x^2) = #i", ["x = #i*#e^(-LAMBERTW(-2, @n1)/2)"]),
    ("x*EXP(x^2) = a", ["x = a*#e^(-LAMBERTW(2*a^2, @n1)/2)"]),
    (
        "x^2*EXP(x^2) = (a + 1)^2*#i",
        [
            "x = -SQRT(2)*(1 + #i)*#e^(-LAMBERTW(#i*(a^2 + 2*a + 1), @n1)/2)*(a + 1)/2",
            "x = SQRT(2)*(1 + #i)*#e^(-LAMBERTW(#i*(a^2 + 2*a + 1), @n1)/2)*(a + 1)/2",
        ],
    ),
    # A negative power, whose reciprocal is a multiple of W for `1/x`.
    ("x*EXP(1/x) = a", ["x = -1/LAMBERTW(-1/a, @n1)"]),
    (
        "x*EXP(1/x^2) = 3",
        [
            "x = SQRT(2)/SQRT(-LAMBERTW(-2/9, -1))",
            "x = SQRT(2)/SQRT(-LAMBERTW(-2/9))",
            "x = 3*#e^(LAMBERTW(-2/9, @n1)/2)",
        ],
    ),
    # Both sides vanish at 0.
    (
        "x^3*EXP(x^2) = x^2",
        [
            "x = 0",
            "x = SQRT(2)*SQRT(LAMBERTW(2))/2",
            "x = #e^(-LAMBERTW(2, @n1)/2)",
        ],
    ),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT, ids=str)
def test_an_equation_that_lambert_w_solves_has_a_family_on_its_branches(
    text, expected
):
    assert sol(text) == expected


#: Over the reals, and within bounds, the solutions are the real members of the
#: families: W at a real `z` is real on branch 0 where `z >= -#e^(-1)`, and on branch -1
#: where `-#e^(-1) <= z < 0`. They come from the real roots of the constant only, the
#: one of a negative constant for an odd power too. A member proved a rational number
#: is written as one.
LAMBERT_REAL = [
    (
        "SOLVE(2^x = x^6, x, Real)",
        "x = -6*LAMBERTW(LN(2)/6)/LN(2) OR x = -6*LAMBERTW(-LN(2)/6)/LN(2)"
        " OR x = -6*LAMBERTW(-LN(2)/6, -1)/LN(2)",
    ),
    ("SOLVE(x*EXP(x) = -1, x, Real)", "false"),
    ("SOLVE(x*EXP(x) = -EXP(-1), x, Real)", "x = -1"),
    (
        "SOLVE(x^3 = #e^x, x, Real)",
        "x = -3*LAMBERTW(-1/3) OR x = -3*LAMBERTW(-1/3, -1)",
    ),
    ("SOLVE(x^3*#e^(-x) = -2, x, Real)", "x = -3*LAMBERTW(2^(1/3)/3)"),
    ("SOLVE(2^x = x^2, x, Real)", "x = -2*LAMBERTW(LN(2)/2)/LN(2) OR x = 2 OR x = 4"),
    (
        "SOLVE(x^4 = 2^x, x, Real)",
        "x = -4*LAMBERTW(LN(2)/4)/LN(2) OR x = -4*LAMBERTW(-LN(2)/4)/LN(2) OR x = 16",
    ),
    ("SOLVE(#e^x = x + 1, x, Real)", "x = 0"),
    ("SOLVE(x^2*#e^x = x, x, Real)", "x = 0 OR x = LAMBERTW(1)"),
    # With a parameter, each branch is real under its condition.
    (
        "SOLVE(x*EXP(x) = a, x, Real)",
        "x = IF(-#e^(-1) <= a < 0, LAMBERTW(a, -1))"
        " OR x = IF(a >= -#e^(-1), LAMBERTW(a))",
    ),
    (
        "SOLVE(x*#e^(k*x) = 1, x, Real)",
        "x = IF(-#e^(-1) <= k < 0, LAMBERTW(k, -1)/k)"
        " OR x = IF(k >= -#e^(-1), LAMBERTW(k)/k)",
    ),
    (
        "SOLVE(2^x = x^6, x, 0, 100)",
        "x = -6*LAMBERTW(-LN(2)/6)/LN(2) OR x = -6*LAMBERTW(-LN(2)/6, -1)/LN(2)",
    ),
    ("SOLVE(2^x = x^2, x, -10, 10)", "x = -2*LAMBERTW(LN(2)/2)/LN(2) OR x = 2 OR x = 4"),
    ("SOLUTIONS(x^3 = #e^x, x, 0, 10)", "[-3*LAMBERTW(-1/3), -3*LAMBERTW(-1/3, -1)]"),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_REAL, ids=str)
def test_the_real_solutions_of_a_lambert_equation_are_its_real_members(text, expected):
    assert simp(text) == expected


#: Over the reals an exponential of a power, `y^p*#e^(d*y^n) = k`, has the solutions of
#: `u*#e^(n*d*u/p) = s^n` in `u = y^n`, for each real `p`th root `s` of `k`: the `n`th
#: root of each `u` that has the sign of `s`, as `y` does.
LAMBERT_REAL_POWERS = [
    (
        "SOLVE(EXP(x^3)*x^8 = 1/2, x, Real)",
        "x = -2*3^(2/3)*(-LAMBERTW(-3*2^(5/8)/16, -1))^(1/3)/3"
        " OR x = -2*3^(2/3)*(-LAMBERTW(-3*2^(5/8)/16))^(1/3)/3"
        " OR x = 2*3^(2/3)*LAMBERTW(3*2^(5/8)/16)^(1/3)/3",
    ),
    (
        "SOLUTIONS(EXP(x^3)*x^8 = 1/2, x, -10, 0)",
        "[-2*3^(2/3)*(-LAMBERTW(-3*2^(5/8)/16, -1))^(1/3)/3,"
        " -2*3^(2/3)*(-LAMBERTW(-3*2^(5/8)/16))^(1/3)/3]",
    ),
    ("SOLVE(x^3*#e^(x^3) = 2, x, Real)", "x = LAMBERTW(2)^(1/3)"),
    # An even power in the exponential: with an odd power beside it the solutions have
    # the sign of the constant, and with an even one they come in pairs.
    (
        "SOLVE(x*#e^(-x^2) = -1/4, x, Real)",
        "x = -SQRT(2)*SQRT(-LAMBERTW(-1/8, -1))/2"
        " OR x = -SQRT(2)*SQRT(-LAMBERTW(-1/8))/2",
    ),
    (
        "SOLVE(x^2*#e^(x^2) = 1, x, Real)",
        "x = -SQRT(LAMBERTW(1)) OR x = SQRT(LAMBERTW(1))",
    ),
    ("SOLVE(x*#e^(-x^2) = 1, x, Real)", "false"),
    ("SOLVE(x^4*#e^(x^2) = -1, x, Real)", "false"),
    ("SOLVE(x*#e^(x^2) = #i, x, Real)", "false"),
    # A negative power, of either.
    (
        "SOLVE(x^2*#e^(1/x) = 5, x, Real)",
        "x = -1/(2*LAMBERTW(SQRT(5)/10)) OR x = -1/(2*LAMBERTW(-SQRT(5)/10, -1))"
        " OR x = -1/(2*LAMBERTW(-SQRT(5)/10))",
    ),
    ("SOLVE(x^(-3) = #e^(x^2), x, Real)", "x = SQRT(6)*SQRT(LAMBERTW(2/3))/2"),
    # Solutions proved rational, one of them at `-#e^(-1)`, where the branches meet.
    (
        "SOLVE(2^(x^2) = 4*x^2, x, Real)",
        "x = -2 OR x = -SQRT(-LAMBERTW(-LN(2)/4))/SQRT(LN(2))"
        " OR x = SQRT(-LAMBERTW(-LN(2)/4))/SQRT(LN(2)) OR x = 2",
    ),
    ("SOLVE(x^2*#e^(-x^2) = #e^(-1), x, Real)", "x = -1 OR x = 1"),
    # The power and the exponential of one `x + c`, with a parameter in it too.
    ("SOLVE((x + 1)^2*#e^(x^2 + 2*x) = 1, x, Real)", "x = -2 OR x = 0"),
    (
        "SOLVE((x + a)^3*#e^((x + a)^3) = 2, x, Real)",
        "x = LAMBERTW(2)^(1/3) - a",
    ),
    # Where both sides vanish the equation holds besides.
    ("SOLVE(x^4*#e^(x^3) = 2*x, x, Real)", "x = 0 OR x = LAMBERTW(2)^(1/3)"),
    # A zero of the divisor that is no zero of the numerator takes no solution away.
    ("SOLVE((x^3*#e^(x^3) - 2)/(x - 1) = 0, x, Real)", "x = LAMBERTW(2)^(1/3)"),
    (
        "SOLVE([x^3*#e^(x^3) = 2, y = x + 1], [x, y], Real)",
        "[x = LAMBERTW(2)^(1/3) AND y = LAMBERTW(2)^(1/3) + 1]",
    ),
    # Powers of two different sums, and a constant with a parameter.
    ("SOLVE((x - 2)*#e^(x^2) = 1, x, Real)", "#e^(x^2)*(x - 2) = 1"),
    ("SOLVE(x^2*#e^(x^3) = a, x, Real)", "x^2*#e^(x^3) - a = 0"),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_REAL_POWERS, ids=str)
def test_an_exponential_of_a_power_is_solved_in_lambert_w_over_the_reals(
    text, expected
):
    assert simp(text) == expected


def test_an_unsolved_exponential_keeps_its_coefficient_after_moving_constants():
    given = parse("SOLVE(x*#e^(x^2) - 2*#e^(x^2) - 1 = 0, x, Real)")
    result = simplify(given, Context())
    assert result.text == "#e^(x^2)*(x - 2) = 1"
    assert simplify(result.exact, Context()).exact == result.exact


def test_real_solutions_with_an_exponential_of_a_power_are_all_found():
    """`x^p*#e^(d*x^n) = k` for each sign and parity of `p` and `n`: every solution given
    solves it, and there are as many as the shape of the curve says. On each side of 0,
    `p*LN(t) + d*(s*t)^n` in `t = ABS(x)`, `s` the sign of `x`, is monotonic, or has one
    extremum, where `t^n = -p/(d*s^n*n)`. A numeric check of what is exact by
    construction, here only."""

    def count(p, n, d, k):
        total = 0
        for sign in (1, -1):
            constant = k * sign**p
            slope = d * sign**n
            if constant < 0:
                continue
            extremum = mpmath.mpf(-p) / (slope * n)
            if extremum <= 0:
                total += 1
                continue
            t = extremum ** (mpmath.mpf(1) / n)
            height = p * mpmath.log(t) + slope * extremum - mpmath.log(constant)
            curvature = -p * n
            total += 2 if height * curvature < 0 else 0
        return total

    x = sp.Symbol("x", real=True)
    powers = (-3, -2, -1, 1, 2, 3)
    for p, n, d, k in itertools.product(powers, powers, (1, -1), (3, -3, 8, -8)):
        residual = x**p * sp.exp(d * x**n) - sp.Rational(1, k)
        found = solving._lambert(residual, x, (), True)
        assert found is not None and len(found) == count(p, n, d, mpmath.mpf(1) / k)
        values = [sp.N(value, 40) for value in found]
        assert len({sp.N(value, 20) for value in values}) == len(values)
        for value in values:
            assert value.is_real and abs(sp.N(residual.subs(x, value), 40)) < 1e-30


def test_complex_solutions_with_an_exponential_of_a_power_are_all_found():
    """`x^p*#e^(d*x^n) = k` over the complexes: each member of the families solves it,
    no two are the same, and in a disk around 0 there are as many as the argument
    principle counts, by the turns of `x^p*#e^(d*x^n) - k` along its edge, where a
    negative `p` makes a pole of order `-p` at 0. For a negative `n` the disk is one of
    `v = 1/x`. A numeric check of what is exact by construction, here only."""

    def count(p, n, d, k, radius):
        angles = (2 * cmath.pi * step / 4000 for step in range(4001))
        values = []
        for angle in angles:
            v = radius * cmath.exp(1j * angle)
            values.append(v**p * cmath.exp(d * v**n) - k)
        turns = [cmath.phase(b / a) for a, b in itertools.pairwise(values)]
        assert max(map(abs, turns)) < 1
        return round(sum(turns) / (2 * cmath.pi)) + max(-p, 0)

    x = sp.Symbol("x", real=True)
    slopes, constants = (1, -sp.I / 2), (-sp.I, sp.Rational(-1, 8), 2 + sp.I)
    for p, n in itertools.product((-3, -2, -1, 1, 2, 3, 4), (-3, -2, -1, 2, 3, 4)):
        for d, k in itertools.product(slopes, constants):
            found = solving._lambert(x**p * sp.exp(d * x**n) - k, x, (), False)
            assert found is not None
            families = [value for value in found if value.free_symbols]
            assert len(families) == abs(p)
            members = []
            for family in families:
                (index,) = family.free_symbols
                member = sp.lambdify(index, family, "mpmath")
                members += [complex(member(branch)) for branch in range(-6, 7)]
            slope, constant = complex(d), complex(k)
            for member in members:
                value = member**p * cmath.exp(slope * member**n)
                assert abs(value - constant) < 1e-8
            # W is above 30 in size on the branches past 6. The edge is where it is
            # between 10 and 20, in the widest gap between two members.
            sign = 1 if n > 0 else -1
            low, high = (
                abs(size * p / (n * slope)) ** (1 / abs(n)) for size in (10, 20)
            )
            sizes = sorted(abs(member) ** sign for member in members)
            sizes = [low, *(size for size in sizes if low < size < high), high]
            gaps = itertools.pairwise(sizes)
            radius = sum(max(gaps, key=lambda gap: gap[1] - gap[0])) / 2
            inside = [member for member in members if abs(member) ** sign < radius]
            assert all(abs(a - b) > 1e-8 for a, b in itertools.combinations(inside, 2))
            assert len(inside) == count(sign * p, abs(n), slope, constant, radius)


LAMBERT_ANSWERS = [
    ("SOLVE(x*EXP(x) = a, x)", "x = LAMBERTW(a, @n1)"),
    (
        "SOLVE(x^2*#e^x = a, x)",
        "x = 2*LAMBERTW(-SQRT(a)/2, @n1) OR x = 2*LAMBERTW(SQRT(a)/2, @n1)",
    ),
    ("SOLUTIONS(x^2*#e^x = x, x)", "[0, LAMBERTW(1), LAMBERTW(1, @n1)]"),
    # A member comes before its family, with a parameter too, and the family after
    # the other symbolic solutions.
    (
        "SOLVE((x + a)*#e^(x + a) = 1, x)",
        "x = LAMBERTW(1) - a OR x = LAMBERTW(1, @n1) - a",
    ),
    (
        "SOLVE((x - a)*(x*#e^x - 1) = 0, x)",
        "x = LAMBERTW(1) OR x = a OR x = LAMBERTW(1, @n1)",
    ),
    # The families of a disjunction share its integer.
    (
        "SOLVE(x*#e^x = 1 OR SIN(x) = 0, x)",
        "x = pi*@n1 OR x = LAMBERTW(1) OR x = LAMBERTW(1, @n1)",
    ),
    (
        "SOLUTIONS(x*#e^x = 1 OR SIN(x) = 0, x)",
        "[pi*@n1, LAMBERTW(1), LAMBERTW(1, @n1)]",
    ),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_ANSWERS, ids=str)
def test_solve_writes_a_lambert_family_as_the_command_does(text, expected):
    assert simp(text) == expected


def test_a_lambert_family_stands_where_its_real_members_fail(monkeypatch):
    """The real members are listed beside the families, which don't depend on them."""

    def failing(*args, **kwargs):
        raise ValueError

    monkeypatch.setattr(solving, "_lambert_members", failing)
    assert sol("x*EXP(x) = 1") == ["x = LAMBERTW(1, @n1)"]


def test_a_lambert_family_is_approximated_with_its_integer_kept():
    """The real members are approximated to numbers, and a family's numbers with its
    integer kept, as `SOLVE(2^x = 3, x)` is `x = 1.584962500 + 9.064720283*#i*@n1`
    under Approximate."""
    assert simp("SOLVE(2^x = x^6, x)", APPROXIMATE) == (
        "x = -0.9011325528 OR x = 1.140879647 OR x = 29.21048705"
        " OR x = -8.656170245*LAMBERTW(-0.05776226504 - 0.1000471778*#i, @n1)"
        " OR x = -8.656170245*LAMBERTW(-0.05776226504 + 0.1000471778*#i, @n1)"
        " OR x = -8.656170245*LAMBERTW(0.05776226504 - 0.1000471778*#i, @n1)"
        " OR x = -8.656170245*LAMBERTW(0.05776226504 + 0.1000471778*#i, @n1)"
        " OR x = -8.656170245*LAMBERTW(-0.1155245300, @n1)"
        " OR x = -8.656170245*LAMBERTW(0.1155245300, @n1)"
    )
    assert simp("SOLVE(x*EXP(x) = 1, x)", APPROXIMATE) == (
        "x = 0.5671432904 OR x = LAMBERTW(1, @n1)"
    )
    assert simp("SOLVE(2^x = 3, x)", APPROXIMATE) == (
        "x = 1.584962500 + 9.064720283*#i*@n1"
    )
    assert simp("SOLVE(2^x = x^6, x, Real)", APPROXIMATE) == (
        "x = -0.9011325528 OR x = 1.140879647 OR x = 29.21048705"
    )
    # The manual's example of Mixed precision's search, which needs none.
    assert sol("3^x = x^2", context=MIXED) == [
        "x = -0.6860267245",
        "x = -1.820478453*LAMBERTW(-0.5493061443, @n1)",
        "x = -1.820478453*LAMBERTW(0.5493061443, @n1)",
    ]


def test_an_exact_lambert_answer_approximates_to_its_real_members():
    """approX of the exact answer gives the real members as numbers, as solving under
    Approximate does."""
    assert simp("APPROX(SOLVE(x*EXP(x) = 1, x))") == (
        "x = 0.5671432904 OR x = LAMBERTW(1, @n1)"
    )
    assert simp("APPROX(SOLVE(2^x = x^2, x))") == (
        "x = -0.7666646959 OR x = 2 OR x = 4"
        " OR x = -2.885390081*LAMBERTW(-0.3465735902, @n1)"
        " OR x = -2.885390081*LAMBERTW(0.3465735902, @n1)"
    )


#: Each side of each equation, a function of `x`, by its text.
LAMBERT_SIDES = {
    "2^x = x^6": (lambda x: 2**x, lambda x: x**6),
    "x*EXP(x) = -1": (lambda x: x * sp.exp(x), lambda x: -1),
    "x^3 = #e^x": (lambda x: x**3, sp.exp),
    "(x - 1)^3 = #e^(2*x)": (lambda x: (x - 1) ** 3, lambda x: sp.exp(2 * x)),
    "x^(-2) = 2^x": (lambda x: x ** (-2), lambda x: 2**x),
    "x^5 = 2^x": (lambda x: x**5, lambda x: 2**x),
    "(x + 1)*#e^(3*x) = 7": (lambda x: (x + 1) * sp.exp(3 * x), lambda x: 7),
    "x^2*#e^x = x": (lambda x: x**2 * sp.exp(x), lambda x: x),
}


@pytest.mark.parametrize("text", LAMBERT_SIDES, ids=str)
def test_every_member_of_a_lambert_family_solves_its_equation(text):
    """Each solution, and each family on every branch tried, solves its equation to 40
    digits. A numeric check of what is exact by construction, here only."""
    left, right = LAMBERT_SIDES[text]
    answers = solved(parse(text), EXACT)
    assert answers
    for answer in answers:
        integers = [s for s in answer.rhs.free_symbols if s.name.startswith("@n")]
        for branch in range(-3, 4) if integers else (0,):
            value = answer.rhs.xreplace({integer: branch for integer in integers})
            one, other = sp.N(left(value), 50), sp.N(right(value), 50)
            assert abs(one - other) <= sp.Float(10) ** -40 * max(abs(one), abs(other), 1)


#: A zero of what the equation divides by, other than where `x + c` is, is no solution
#: where the numerator is proved not to vanish there, so the families stand; where it may
#: vanish, as at 1 for `x*#e^x = #e`, the equation is solved as before.
LAMBERT_DIVIDED = [
    ("SOLVE(x*#e^x = 1/(x + 1)*(x + 1), x)", "x = LAMBERTW(1) OR x = LAMBERTW(1, @n1)"),
    ("SOLVE((x*#e^x - 1)/(x - 1) = 0, x)", "x = LAMBERTW(1) OR x = LAMBERTW(1, @n1)"),
    ("SOLVE((x*#e^x - 1)/(x^2 - 2) = 0, x)", "x = LAMBERTW(1) OR x = LAMBERTW(1, @n1)"),
    (
        "SOLVE((x^2*#e^x - x)/(x - 1) = 0, x)",
        "x = 0 OR x = LAMBERTW(1) OR x = LAMBERTW(1, @n1)",
    ),
    ("SOLVE((x*#e^x - 1)/(x^2 + 1) = 0, x, Real)", "x = LAMBERTW(1)"),
    ("SOLVE((x*#e^x - #e)/(x - 1) = 0, x)", "x*#e^x = #e"),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_DIVIDED, ids=str)
def test_a_lambert_family_stands_where_no_member_is_a_pole(text, expected):
    assert simp(text) == expected


#: Over the reals, a constant that isn't real leaves no real solution, since
#: `y^q*#e^(r*y)` is real for a real `y`; one with a parameter need only be real wherever
#: it is defined.
LAMBERT_REAL_CONSTANTS = [
    ("SOLVE(x*#e^x = #i, x, Real)", "false"),
    (
        "SOLVE(a*x*#e^x = 1, x, Real)",
        "x = IF(a <= -#e OR a > 0, LAMBERTW(1/a)) OR x = IF(a <= -#e, LAMBERTW(1/a, -1))",
    ),
    (
        "SOLVE(x*#e^x = 1/a, x, Real)",
        "x = IF(a <= -#e OR a > 0, LAMBERTW(1/a)) OR x = IF(a <= -#e, LAMBERTW(1/a, -1))",
    ),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_REAL_CONSTANTS, ids=str)
def test_a_lambert_equation_over_the_reals_takes_its_constant_as_real_or_not(
    text, expected
):
    assert simp(text) == expected


def test_the_real_solution_at_the_branch_point_of_w_is_the_number():
    """W at `-#e^(-1)` is -1 on both real branches, whatever form the argument has: sympy
    evaluates it only where the argument is written as `-exp(-1)`."""
    x = sp.Symbol("x")
    argument = -sp.exp(-1) * (sp.sqrt(5 + 2 * sp.sqrt(6)) - sp.sqrt(2)) / sp.sqrt(3)
    assert solving._lambert(x * sp.exp(x) - argument, x, (), True) == [-1]


#: Equations of other forms are solved as before: in a principal logarithm or root, with
#: a symbolic exponent, or with three kinds of exponential.
LAMBERT_UNCHANGED = [
    ("x = LN(x) + 2", ["x = -LAMBERTW(-#e^(-2))", "x = -LAMBERTW(-#e^(-2), -1)"]),
    ("x^x = 2", ["x = #e^LAMBERTW(LN(2))"]),
    ("SQRT(x) = #e^x", ["#e^x - SQRT(x) = 0"]),
    ("2^x = x^b", ["2^x - x^b = 0"]),
    ("#e^(2*x) = x*#e^x + 1", ["#e^(2*x) - x*#e^x = 1"]),
]


@pytest.mark.parametrize(("text", "expected"), LAMBERT_UNCHANGED, ids=str)
def test_other_equations_in_exponentials_are_not_solved_as_lambert_ones(text, expected):
    assert sol(text, ("x",)) == expected


# -- identities ---------------------------------------------------------------


def test_an_identity_solves_to_an_arbitrary_value():
    assert sol("x = x") == ["x = @1"]


def test_an_assignment_or_a_definition_is_solved_for_its_value():
    assert sol("a := x^2 - 9", ("x",)) == ["x = -3", "x = 3"]
    assert sol("W(k) := k^2 - 4") == ["k = -2", "k = 2"]


@pytest.mark.parametrize(
    "text", ["x/x = 1", "x/(x + 2) + 2/(x + 2) = 1", "SOLVE(x/x = 1)"]
)
def test_an_equation_whose_variable_cancels_is_solved_for_it(text):
    """`x/x = 1` cancels to `1 = 1` before a variable is chosen, but is still an equation
    in `x`: every value except the poles is a solution."""
    if text.startswith("SOLVE"):
        assert simplify(parse(text), EXACT).text == "true"
    else:
        assert sol(text) == ["x = @1"]


@pytest.mark.parametrize(
    "text",
    [
        "(x^2 - 1)/(x - 1) = x + 1",
        # Zero over a common denominator, for which solveset finds no solution.
        "1/(x - 1) + 1 = x/(x - 1)",
        "1/x + 1/(x*(x - 1)) = 1/(x - 1)",
    ],
)
def test_a_rational_identity_solves_to_an_arbitrary_value(text):
    """Every value where both sides are defined is a solution, and the arbitrary value
    is the only way to express "everything except the poles"."""
    assert sol(text) == ["x = @1"]


def test_the_arbitrary_counter_comes_from_the_context():
    """This lets the session keep one counter across commands, while the answer depends
    only on the tree and the context."""
    assert sol("x = x", context=Context(arbitrary_index=2)) == ["x = @2"]
    assert sol("x = x", context=Context(arbitrary_index=7)) == ["x = @7"]


# -- inequalities -------------------------------------------------------------


INEQUALITIES = [
    # An interval is one chained entry.
    ("x^2 < 4", ["-2 < x < 2"]),
    ("x^2 <= 4", ["-2 <= x <= 2"]),
    # A union gives one entry per piece, like several roots.
    ("ABS(3*x + 2) > 5", ["x < -7/3", "x > 1"]),
    # A half-line is a single relation, with the variable on the left.
    ("2*x > 6", ["x > 3"]),
    ("2*x >= 6", ["x >= 3"]),
    # The variable is isolated, not left inside `-3 < x - 2 < 3`.
    ("ABS(x - 2) < 3", ["-1 < x < 5"]),
    # A periodic inequality without bounds is left as it is, as in Derive 6.10: one
    # period's ranges are not its solutions.
    ("SIN(x) > 0", ["SIN(x) > 0"]),
]


#: Derive 6.10's answers.
UNBOUNDED_PERIODIC = [
    ("SOLVE(SIN(x) > 0, x)", "SIN(x) > 0"),
    ("SOLVE(COS(x) > 1/2, x)", "COS(x) > 1/2"),
    ("SOLVE(SIN(x) > 2, x)", "false"),
    ("SOLVE(SIN(x) <= 1, x)", "true"),
    # Not in Derive's answers: an inequation is left as it is too.
    ("SOLVE(SIN(x) /= 0, x)", "SIN(x) /= 0"),
    ("SOLVE(TAN(x)^2 < 3, x)", "TAN(x)^2 < 3"),
]


@pytest.mark.parametrize(("text", "expected"), UNBOUNDED_PERIODIC, ids=str)
def test_a_periodic_inequality_without_bounds_stays_unsolved(text, expected):
    assert simp(text) == expected


#: Derive 6.10's answers.
MERGED_RANGES = [
    ("SOLVE(x > SQRT(2) OR x < 1 OR (x > -7 AND x < -6), x)", "x < 1 OR x > SQRT(2)"),
    ("SOLVE(x < 1 OR (x > -7 AND x < -6), x)", "x < 1"),
    ("SOLVE(x^2 < 1 OR x^2 < 4, x)", "-2 < x < 2"),
    ("SOLVE(x > 1 OR x > 2, x)", "x > 1"),
    ("SOLVE(x^2 > 4 OR x > 5, x)", "x < -2 OR x > 2"),
    ("SOLVE((x > 0 AND x < 2) OR (x > 1 AND x < 3), x)", "0 < x < 3"),
    ("SOLVE(x < 1 OR x <= 1, x)", "x <= 1"),
    ("SOLVE(x <= 1 OR x > 1, x)", "true"),
    # Ranges apart stay apart, and so do points.
    ("SOLVE(x > 3 OR x < 1, x)", "x < 1 OR x > 3"),
    ("SOLVE(x^2 = 4 OR x > 5 OR x > 6, x)", "x = -2 OR x = 2 OR x > 5"),
    ("SOLVE(x > 1 OR x > 2 OR a = b, x)", "x > 1 OR a = b"),
    ("SOLVE(x > 1 OR x > 2, x, 0, 5)", "1 < x <= 5"),
    # A point inside a range is part of it, and one at its open end closes it.
    ("SOLVE(x = 2 OR x > 1, x)", "x > 1"),
    ("SOLVE(x = SQRT(2) OR x > 1, x)", "x > 1"),
    ("SOLVE(x = 1 OR x > 1, x)", "x >= 1"),
    ("SOLVE(x^2 = 1 OR x^2 < 1, x)", "-1 <= x <= 1"),
    ("SOLVE(x = 2 OR x = 0 OR x > 1, x)", "x = 0 OR x > 1"),
    ("SOLVE(x = 3 OR x /= 5, x)", "x = 3 OR x /= 5"),
    ("SOLVE(x = a OR x > 1, x)", "x = a OR x > 1"),
]


@pytest.mark.parametrize(("text", "expected"), MERGED_RANGES, ids=str)
def test_a_range_inside_or_across_another_is_joined_with_it(text, expected):
    assert simp(text) == expected


def test_the_solve_command_joins_ranges_too():
    assert sol("x > 1 OR x > 2") == ["x > 1"]
    assert sol("x^2 < 1 OR x^2 < 4") == ["-2 < x < 2"]


@pytest.mark.parametrize(("text", "expected"), INEQUALITIES, ids=str)
def test_an_inequality_solves_to_the_range_it_describes(text, expected):
    assert sol(text) == expected


def test_a_symbolic_inequality_turns_under_a_negative_coefficient():
    assert sol("-2*x + 3*y <= 7", ("x",)) == ["x >= 3*y/2 - 7/2"]


def test_an_unequality_is_solved_too():
    """Every value but the real solutions of the equation."""
    assert sol("x /= 3") == ["x /= 3"]
    assert sol("x^2 /= 4") == ["x /= -2 AND x /= 2"]
    assert sol("x^2 /= -4") == ["x = @1"]
    assert sol("x /= x") == []


def test_an_inequality_that_always_holds_is_an_identity():
    assert sol("x^2 >= 0") == ["x = @1"]


def test_inequalities_in_several_variables_are_left_unsolved():
    # The solutions are a region, which no list of values describes.
    assert sol("[x + y > 0, x - y < 0]", ("x", "y")) == ["x + y > 0 AND x - y < 0"]


def test_an_unsolved_inequality_keeps_its_operator():
    """The residual of a `<` is still a `<`, not an equation."""
    assert sol("x^3 < SIN(x)") == ["x^3 - SIN(x) < 0"]


# -- the sets sympy answers with ----------------------------------------------


#: One case per set head sympy returns, with the equivalent Derive relations. Author
#: notation has no sets, so `Interval` becomes a chain, `Union` one entry per piece,
#: `EmptySet` no entries, `FiniteSet` one entry per element, and the whole complex
#: plane `@n`. `Complement` has its own section below, since its result depends on
#: what can be proved about the excluded values.
SETS = [
    ("x^2 < 1", ["-1 < x < 1"]),
    ("x^2 > 1", ["x < -1", "x > 1"]),
    ("#e^x = 0", []),
    ("x^2 + 1 = 0", ["x = #i", "x = -#i"]),
    ("x^2 + 1 > 0", ["x = @1"]),
]


@pytest.mark.parametrize(("text", "expected"), SETS, ids=str)
def test_a_solution_set_is_written_in_the_notation_derive_has(text, expected):
    """The solver must convert sets to relations.

    Otherwise a set reaches the printer and is shown as inert text like
    `Interval(-1, 1)`, or worse, read back as the notation's `INTERVAL`, a limit's
    range, which looks like an answer but isn't.

    So each entry is checked to be a real relation, not `Kind.STRING`, as well as for
    its text.
    """
    answers = solve(parse(text), EXACT)
    assert [answer.text for answer in answers] == expected
    for answer in answers:
        assert answer.node.kind is not Kind.STRING


def test_a_chained_answer_reads_back_as_what_it_says():
    """Results are reparsed from their text, so the chain must be valid syntax. It
    nests to the left, which the renderer already draws flat."""
    answer = solve(parse("x^2 < 4"), EXACT)[0]
    assert answer.text == "-2 < x < 2"
    assert answer.node.kind is parse("-2 < x < 2").kind
    assert answer.node == parse("-2 < x < 2")


# -- excluded values ----------------------------------------------------------
#
# Typically a rational equation with a parameter in the numerator: sympy answers
# `Complement({2*m}, {0})` for `1 - 2*m/r = 0`, since clearing the denominator requires
# `r` to be nonzero. A candidate is dropped only if provably excluded, which matches
# the original's answers.


EXCLUSIONS = [
    # The original answers `[r = 2*m]`, and so does this: `2*m` is not provably zero.
    # Keeping it hides nothing, since with `m` zero there is no solution at all.
    ("1 - 2*m/r = 0", "r", ["r = 2*m"]),
    ("1 - 2*0/r = 0", "r", []),
    # The only candidate is provably excluded: no solution.
    ("1/r = 0", "r", []),
    ("a/x = b", "x", ["x = a/b"]),
    ("(x^2 - a^2)/(x*(x - a)) = 0", "x", ["x = -a"]),
    ("1/x + 1/(x + a) = 0", "x", ["x = -a/2"]),
    ("(r^2 - a)/(r - 1) = 0", "r", ["r = -SQRT(a)", "r = SQRT(a)"]),
    # Simplify cancels these before solving, and the remaining candidate is where the
    # original equation divides by zero.
    ("(x^2 - 1)/(x - 1) = 2", "x", []),
    ("x^2/x = 0", "x", []),
    ("(x - 1)^2/(x - 1) = 0", "x", []),
    ("x^(-1)*x^2 = 0", "x", []),
    ("x/(x - 2) = 2/(x - 2)", "x", []),
    ("(x^2 - 1)/(x - 1) = 3", "x", ["x = 2"]),
    ("x^2*(x - 2)/(x - 2) = 0", "x", ["x = 0"]),
    # `r = 2*m` divides by zero only for one value of `m`, so it isn't provably excluded.
    ("(1 - 2*m/r)*r/r = 0", "r", ["r = 2*m"]),
    # The divisor vanishes on a family of its own, which excludes no member of the
    # solution families.
    (
        "4/(3*(COS(t) - 1)) + 4 = 0",
        "t",
        ["t = 2*pi*@n1 - ACOS(2/3)", "t = 2*pi*@n1 + ACOS(2/3)"],
    ),
]


@pytest.mark.parametrize(("text", "variable", "expected"), EXCLUSIONS, ids=str)
def test_a_candidate_survives_unless_it_is_provably_excluded(text, variable, expected):
    assert sol(text, (variable,)) == expected


def test_a_declaration_that_settles_the_exclusion_answers_the_same():
    """Declaring the parameter nonzero settles the exclusion, and the answer must not
    change: a candidate kept for lack of proof is the same as one proven valid."""
    state = ParseState()
    name, domain = domain_of_node(parse("m :epsilon Real (0, inf)", state))
    context = Context(domains={name: domain})
    assert sol("1 - 2*m/r = 0", ("r",), context=context) == ["r = 2*m"]


def test_an_exclusion_from_a_solution_family_is_its_condition():
    """`SIN(x)/(x - a) = 0` excludes `a` from the multiples of pi, a member of them for
    some values of `a` only, and `SIN(x)/x = 0` excludes 0, the member at `@n1 = 0`. The
    family is written less that member, as a solution that holds under a condition is
    written."""
    assert sol("SIN(x)/(x - a) = 0", ("x",)) == ["x = IF(a /= pi*@n1, pi*@n1)"]
    assert sol("SIN(x)/x = 0") == ["x = IF(@n1 /= 0, pi*@n1)"]
    assert sol("SIN(x)/(x*(x - pi)) = 0") == ["x = IF(@n1 /= 0 AND @n1 /= 1, pi*@n1)"]
    # Where the excluded values are proved no members, the family is whole.
    assert sol("SIN(x)/(x - 1) = 0") == ["x = pi*@n1"]
    assert sol("(1 - COS(x))/x^2 = 0") == ["x = IF(@n1 /= 0, 2*pi*@n1)"]


# -- systems ------------------------------------------------------------------


SYSTEMS = [
    ("[x + y = 3, x - y = 1]", (), ["x = 2 AND y = 1"]),
    # Linear in the solution variables, arbitrary in everything else.
    (
        "[2*a^2*x + 3*y = 7, x - 5*y = 0]",
        (),
        ["x = 35/(10*a^2 + 3) AND y = 7/(10*a^2 + 3)"],
    ),
    # A singular consistent system is parametrized, with the free variable replaced by
    # an arbitrary value.
    ("[x + 3*y = 1, 2*x + 6*y = 2]", (), ["x = @1 AND y = 1/3 - @1/3"]),
    # An inconsistent system has no solutions.
    ("[x + 3*y = 1, 2*x + 6*y = 3]", (), []),
    # Variables not solved for remain on the right side.
    ("[x + y + z = 1, x - y = 0]", ("x", "y"), ["x = 1/2 - z/2 AND y = 1/2 - z/2"]),
    ("[x + y + z = 1, x - y = 0]", ("x", "z"), ["x = y AND z = 1 - 2*y"]),
    # An expression in a system means `u = 0`, as on its own.
    ("[a - 1, b - 2]", ("a", "b"), ["a = 1 AND b = 2"]),
    ("[x - y, y = 2]", ("x", "y"), ["x = 2 AND y = 2"]),
    ("[0, 0]", ("x", "y"), ["x = @1 AND y = @2"]),
    # A conjunction of equations is a system too.
    ("x + y = 3 AND x - y = 1", ("x", "y"), ["x = 2 AND y = 1"]),
    # So is an equation between matrices, here between column vectors.
    ("[[1, 2], [3, 4]] . [[x], [y]] = [[1], [2]]", ("x", "y"), ["x = 0 AND y = 1/2"]),
    # An element that is several equations adds each to the system.
    ("[[x, y] = [1, 2], z = 3]", ("x", "y", "z"), ["x = 1 AND y = 2 AND z = 3"]),
    ("[x = 1 AND y = 2, z = 3]", (), ["x = 1 AND y = 2 AND z = 3"]),
    ("[x, y] = [1, 2] AND z = 3", ("x", "y", "z"), ["x = 1 AND y = 2 AND z = 3"]),
    ("[[x = 1, y = 2], [z = 3]]", (), ["x = 1 AND y = 2 AND z = 3"]),
    # The fixed vector of a Markov chain (ERIC ED355113, p. 12): `s . M = s` with `s :=
    # [x, y, z]` is three equations, one of them dependent.
    (
        "[[x, y, z] . [[1/2, 3/10, 1/5], [3/10, 2/5, 3/10], [1/5, 2/5, 2/5]] = [x, y, z],"
        " x + y + z = 1]",
        (),
        ["x = 24/71 AND y = 26/71 AND z = 21/71"],
    ),
    # Anything else beside an equation is no system.
    ("[x = 1 OR y = 2, z = 3]", ("x", "y", "z"), ["[x = 1 OR y = 2, z = 3] = 0"]),
]


@pytest.mark.parametrize(("text", "variables", "expected"), SYSTEMS, ids=str)
def test_a_system_solves_to_one_entry_holding_the_solution_vector(
    text, variables, expected
):
    assert sol(text, variables) == expected


def test_a_system_nonlinear_in_its_variables_is_solved_too():
    """Beyond the original, which only solves linear systems and refers the rest to a
    five-step manual procedure. One entry per solution, as elsewhere."""
    assert sol("[x^2 + y^2 = 1, y = x]", ("x", "y")) == [
        "x = -SQRT(2)/2 AND y = -SQRT(2)/2",
        "x = SQRT(2)/2 AND y = SQRT(2)/2",
    ]
    assert sol("[x*y = 6, x + y = 5]", ("x", "y")) == [
        "x = 2 AND y = 3",
        "x = 3 AND y = 2",
    ]


def test_a_nonlinear_system_gives_its_free_variables_arbitrary_values():
    """As a singular linear system does, each solution with its own."""
    assert sol("[x*y = 1]", ("x", "y")) == ["x = 1/@1 AND y = @1"]
    assert sol("[x^2 + y^2 = t^2]", ("x", "y", "t")) == [
        "x = @1 AND y = @2 AND t = -SQRT(@1^2 + @2^2)",
        "x = @3 AND y = @4 AND t = SQRT(@3^2 + @4^2)",
    ]


def test_a_nonlinear_system_with_a_cubic_resolvent_has_all_four_solutions():
    """Eliminating `y` leaves a quartic with the root 2 and an irreducible cubic.

    The cubic's three real roots are written in Viete's trigonometric form, both `x`
    and `y` as a root of its own eliminating cubic, as a single equation writes them.
    """
    answers = sol("[x^2 + y = 7, x + y^2 = 11]", ("x", "y"))
    assert len(answers) == 4
    assert "x = 2 AND y = 3" in answers
    assert (
        "x = -2*SQRT(34)*SIN(pi/6 - ACOS(317*SQRT(34)/2312)/3)/3 - 2/3"
        " AND y = 8*SQRT(3)*COS(ACOS(69*SQRT(3)/128)/3)/3 - 1"
    ) in answers
    assert not any("#i" in answer for answer in answers)


def test_a_polynomial_system_writes_each_variable_as_a_root_of_its_eliminant():
    """`a`, `b` and `c` are each a root of `t^3 - 3*t^2 + 1`, written in cosines as
    for `SOLVE(t^3 - 3*t^2 + 1 = 0, t)`, and the solutions are its six permutations.
    Solving the basis by substitution would write `b` through a quadratic in Cardano's
    complex cube roots of `c`."""
    answers = sol(
        "[a^2 + b^2 + c^2 = 9, a^3 + b^3 + c^3 = 24, a + b + c = 3]", ("a", "b", "c")
    )
    roots = ["2*COS(pi/9) + 1", "1 - 2*SIN(pi/18)", "1 - 2*COS(2*pi/9)"]
    assert sorted(answers) == sorted(
        f"a = {p} AND b = {q} AND c = {r}"
        for p, q, r in itertools.permutations(roots)
    )
    # A cubic with one real root has it and the complex pair in Cardano's radicals.
    answers = sol(
        "[a^2 + b^2 + c^2 = 9, a^3 + b^3 + c^3 = 30, a + b + c = 3]", ("a", "b", "c")
    )
    assert len(answers) == 6
    assert all(answer.count("#i") == 2 for answer in answers)
    # A rational root and two quadratic ones.
    assert "a = 1 AND b = 1 - SQRT(2) AND c = SQRT(2) + 1" in sol(
        "[a^2 + b^2 + c^2 = 7, a^3 + b^3 + c^3 = 15, a + b + c = 3]", ("a", "b", "c")
    )


def test_a_polynomial_system_keeps_its_non_real_solutions():
    """As for `SOLVE(x^5 + x + 1 = 0, x)`: the roots of `x^2 + x + 1` are as much
    solutions as the complex roots of the cubic factor."""
    answers = sol("[x^5 + x + y = 0, y = 1]", ("x", "y"))
    assert len(answers) == 5
    assert "x = -1/2 - SQRT(3)*#i/2 AND y = 1" in answers


def test_a_polynomial_system_keeps_the_roots_of_a_quintic_as_its_equations():
    """Besides `[x = -1, y = 1, z = 1]`, `[x = 1, y = 1, z = 1]` and four non-real
    solutions on `3*z^2 - 2*z + 1`, `z` can be a root of a quintic with no radicals.
    Those solutions come last, as the reduced equations of that part alone, with `y`
    written in `z`."""
    eqn = "[x^2*y + 3*y*z = 4, 2*y^2 - 3*x^2*z = -1, 2*y*z^2 - z^2 = 1]"
    answers = sol(eqn, ("x", "y", "z"))
    assert len(answers) == 7
    assert answers[0] == "x = -1 AND y = 1 AND z = 1"
    rest = answers[-1]
    assert rest.endswith(" AND 6*z^5 - 6*z^4 - 9*z^3 - 7*z^2 - 3*z = 1")
    assert " AND y = " in rest and "x = " not in rest


#: Lagrange's conditions for the extremes of `x^4 + y^4 - 4*x*y` on a circle, with `t` the
#: multiplier. The eliminant in `t` is `(t^2 - 26*t + 7)*(t^3 - 56*t^2 + 636*t - 2052)`.
LAGRANGE = (
    "[4*x^3 - 2*t*x - 4*y + 2*t = 0, -4*x + 4*y^3 - 2*t*y + 2*t = 0,"
    " (x - 1)^2 + (y - 1)^2 = 9]"
)

#: The real root of the cubic factor of the eliminant of `LAGRANGE`.
LAGRANGE_ROOT = (
    "2^(1/3)*((9*SQRT(3561) + 21523)^(1/3) + (21523 - 9*SQRT(3561))^(1/3))/3 + 56/3"
)

#: The real solutions of `LAGRANGE`, in numbers.
LAGRANGE_REAL = {
    "[-1.121320343, -1.121320343, 0.2720779386]",
    "[0.8378542392, 3.995614920, 42.02936243]",
    "[3.121320343, 3.121320343, 25.72792206]",
    "[3.995614920, 0.8378542392, 42.02936243]",
}


def test_a_polynomial_system_writes_the_solutions_on_a_cubic_factor():
    """Derive 6 gives only the two solutions on the quadratic factor. The six on the
    cubic one are written by formula, `y` and `x` from a quadratic in `t`: `y = -t^2/12
    + 25*t/6 - 51/2 +- SQRT(-t^2 + 49*t - 283)/2` and `x` with the other sign. They are
    the solutions found in numbers."""
    answers = sol(LAGRANGE, ("x", "y", "t"))
    assert len(answers) == 8
    assert answers[:2] == [
        "x = 1 - 3*SQRT(2)/2 AND y = 1 - 3*SQRT(2)/2 AND t = 13 - 9*SQRT(2)",
        "x = 3*SQRT(2)/2 + 1 AND y = 3*SQRT(2)/2 + 1 AND t = 9*SQRT(2) + 13",
    ]
    assert sum(answer.endswith(f" AND t = {LAGRANGE_ROOT}") for answer in answers) == 2
    assert all(answer.startswith("x = ") and " AND y = " in answer for answer in answers)
    written = f"APPROX(SOLUTIONS({LAGRANGE}, [x, y, t]))"
    numeric = f"SOLUTIONS({LAGRANGE}, [x, y, t])"
    assert len(elements(written)) == 8
    assert elements(written) == elements(numeric, APPROXIMATE)


def test_a_polynomial_system_s_branch_by_formula_needs_no_budgeted_solve(monkeypatch):
    """The cubic factor's branch is written by formula, not by `solve`, which on the
    whole system doesn't end in minutes."""
    answers = sol(LAGRANGE, ("x", "y", "t"))
    monkeypatch.setattr(solving, "_SOLVED_BRANCH", 1)
    assert sol(LAGRANGE, ("x", "y", "t")) == answers


def test_a_polynomial_system_s_real_solutions_on_a_cubic_factor():
    """The real root of the cubic gives two real solutions, its non-real roots none."""
    solutions = simp(f"SOLUTIONS({LAGRANGE}, [x, y, t], Real)")
    assert "#i" not in solutions
    assert len(elements(f"SOLUTIONS({LAGRANGE}, [x, y, t], Real)")) == 4
    assert solutions.count(f", {LAGRANGE_ROOT}]") == 2
    assert elements(f"APPROX(SOLUTIONS({LAGRANGE}, [x, y, t], Real))") == LAGRANGE_REAL
    numeric = f"SOLUTIONS({LAGRANGE}, [x, y, t], Real)"
    assert elements(numeric, APPROXIMATE) == LAGRANGE_REAL


def test_a_polynomial_system_s_branch_cubic_in_a_variable_is_written_by_cardano():
    """`x` is a root of `x^3 + x*y + 1` at each of the three roots of `y^3 - y - 1`."""
    answers = sol("[x^3 + x*y + 1 = 0, y^3 - y - 1 = 0]", ("x", "y"))
    assert len(answers) == 9
    assert all(answer.startswith("x = ") for answer in answers)
    text = "SOLUTIONS([x^3 + x*y + 1 = 0, y^3 - y - 1 = 0], [x, y])"
    assert elements(f"APPROX({text})") == elements(text, APPROXIMATE)


def test_a_polynomial_system_s_branch_without_a_formula_stays_as_its_equations():
    """On the cubic factor of the eliminant in `z`, `y` is a root of a sextic, and
    `solve` gives nothing for the branch, and no other order of the variables writes
    it: it is left as its reduced equations in the listed order."""
    eqn = "[x^2 + y^2 + z = 1, x - y^3 = -2, z^3 - z = 1]"
    assert sol(eqn, ("x", "y", "z")) == [
        "x = y^3 - 2 AND y^6 - 4*y^3 + y^2 + z = -3 AND z^3 - z = 1"
    ]


@pytest.mark.parametrize("order", list(itertools.permutations("xyt")))
def test_a_polynomial_system_writes_the_same_solutions_in_every_order(order):
    """Eliminated to `x` or `y`, the eliminant of `LAGRANGE` is a quadratic times an
    irreducible sextic, which leaves six solutions as equations; eliminated to `t`, all
    eight are written. Every order of the variables gets the eight, each written in
    the order listed."""

    def solutions(variables):
        answers = sol(LAGRANGE, variables)
        parts = [[part.split(" = ", 1) for part in a.split(" AND ")] for a in answers]
        assert all([name for name, _ in part] == list(variables) for part in parts)
        return {frozenset((name, value) for name, value in part) for part in parts}

    found = solutions(order)
    assert len(found) == 8
    assert found == solutions(("x", "y", "t"))


def test_a_polynomial_system_without_a_written_order_keeps_the_listed_one():
    """The eliminant in each variable has a factor whose roots aren't written in
    radicals, so no order writes the solutions: they stay as the equations of the
    listed order, eliminated to `t`, and trying the others costs little."""
    eqn = (
        "[4x^3 - 4y - 2t*(x - 1) = 0, 4y^3 - 4x - 2t*(y - 2) = 0,"
        " (x - 1)^2 + (y - 2)^2 = 9]"
    )
    (answer,), units = budget.counted(lambda: sol(eqn, ("x", "y", "t")))
    x, y, t = answer.split(" AND ")
    assert x.startswith("x = ") and y.startswith("y = ")
    assert t.startswith("36*t^8 - ") and "x" not in t and "y" not in t
    assert units < 1_000_000


#: Lagrange's conditions for the extremes of `x^4 + y^4 - 4*x*y` on an ellipse. The
#: eliminant in `t` is an irreducible quartic, each of whose roots is `t` at two
#: solutions; in `x` and in `y` it is an irreducible octic, a quartic in the square.
ELLIPSE = "[4x^3 - 4y - 2t*x = 0, 4y^3 - 4x - 8t*y = 0, x^2 + 4y^2 = 9]"


def test_a_polynomial_system_too_large_to_write_is_left_as_equations():
    """By the quartic formula, `y = +-SQRT(r(t))` and `x = y*p(t)` are values of 1260
    operations, solutions of 13,000 characters that take half a minute to write;
    matching combinations of each variable's roots takes a minute more. The branch is
    left as its reduced equations within a few million units of work, about a second,
    and Approximate solves them."""
    answers, units = budget.counted(lambda: sol(ELLIPSE, ("x", "y", "t")))
    assert answers == [
        "x = y*(594184*t^3 - 11914569*t^2 + 15373316*t - 1955700)/3340860"
        " AND 3340860*y^2 - 594184*t^3 + 11914569*t^2 - 22055036*t = -1955700"
        " AND 2312*t^4 - 49113*t^3 + 142534*t^2 - 138924*t = -40320"
    ]
    assert units < 5_000_000
    assert len(elements(f"SOLUTIONS({ELLIPSE}, [x, y, t])", APPROXIMATE)) == 8


def test_a_system_in_shape_position_writes_the_others_in_the_last_variable():
    """`y = 0` makes `x` a root of the quintic, written as its equation, as for `SOLVE((x
    - 1)*(x^5 + x + 3) = 0, x)`."""
    assert sol("[y = x^5 + x + 3, (x - 1)*y = 0]", ("y", "x")) == [
        "y = 5 AND x = 1",
        "y = 0 AND x^5 + x = -3",
    ]
    assert sol("[x^5 + x + 3 = y, x = y + 1]", ("x", "y")) == [
        "x = y + 1 AND y^5 + 5*y^4 + 10*y^3 + 10*y^2 + 5*y = -5"
    ]


def test_a_complex_equation_in_real_variables_is_split_into_its_parts():
    state = ParseState()
    domains = dict(
        domain_of_node(parse(f"{name} :epsilon Real", state)) for name in "xy"
    )
    context = Context(domains=domains)
    assert sol("3*x - (2 + #i)*y = -3*#i", ("x", "y"), context=context) == [
        "x = 2 AND y = 3"
    ]


def test_the_conjugate_of_a_complex_variable_makes_two_real_unknowns():
    state = ParseState()
    name, domain = domain_of_node(parse("z :epsilon Complex", state))
    context = Context(domains={name: domain})
    eqn = "(1 + #i)*z + (2 - #i)*CONJ(z) = -3*#i"
    assert sol(eqn, ("z",), context=context) == ["z = 2 + 3*#i"]
    assert sol(eqn, context=context) == ["z = 2 + 3*#i"]


def test_a_complex_variable_of_given_modulus_is_on_a_circle():
    state = ParseState()
    name, domain = domain_of_node(parse("z :epsilon Complex", state))
    context = Context(domains={name: domain})
    assert sol("ABS(z) = 2", ("z",), context=context) == ["z = 2*unit_circle"]
    assert sol("3*ABS(z) - 6 = 0", ("z",), context=context) == ["z = 2*unit_circle"]
    assert sol("ABS(z) = -1", ("z",), context=context) == []
    # A real variable of given absolute value is one of two numbers.
    assert sol("ABS(x) = 5", ("x",)) == ["x = -5", "x = 5"]


def test_a_complex_variable_at_a_given_distance_from_a_point_is_on_a_circle():
    """Derive answers `ABS(z - 1) = 2` with `z = 2*unit_circle + 1`."""
    state = ParseState()
    name, domain = domain_of_node(parse("z :epsilon Complex", state))
    context = Context(domains={name: domain})
    assert sol("ABS(z - 1) = 2", ("z",), context=context) == ["z = 2*unit_circle + 1"]
    # The argument's coefficient scales the radius, and its phase is the circle's.
    assert sol("ABS(2*z - 2 + 4*#i) = 6", ("z",), context=context) == [
        "z = 3*unit_circle + 1 - 2*#i"
    ]
    assert sol("ABS(#i*z + 1) = 3", ("z",), context=context) == [
        "z = 3*unit_circle + #i"
    ]
    assert sol("ABS(z - a) = 2", ("z",), context=context) == ["z = a + 2*unit_circle"]
    assert sol("ABS(z - 1) = -2", ("z",), context=context) == []
    # Where `a` is 0 this is no circle, and other loci have no such form.
    for text in ("ABS(a*z - 1) = 2", "ABS(z - 1) + ABS(z + 1) = 4"):
        assert sol(text, ("z",), context=context) == [text]


def test_the_modulus_of_a_complex_variable_makes_two_real_unknowns():
    state = ParseState()
    name, domain = domain_of_node(parse("z :epsilon Complex", state))
    context = Context(domains={name: domain})
    # `ABS(z) = 25/6` there, and `25/6 - 7/6 = 3`.
    eqn = "ABS(z) + z = 3 + 4*#i"
    assert sol(eqn, ("z",), context=context) == ["z = -7/6 + 4*#i"]
    # The same when the variable is left to be chosen, as Solve does with only one.
    assert sol(eqn, context=context) == ["z = -7/6 + 4*#i"]
    assert sol("z*ABS(z) = 2*#i", ("z",), context=context) == ["z = SQRT(2)*#i"]
    assert sol("ABS(z)^2 + z = 3 + #i", ("z",), context=context) == [
        "z = -2 + #i",
        "z = 1 + #i",
    ]
    # Squaring the modulus away gives `a/2 - 8/a + 4*#i`, whose modulus is `a/2 + 8/a`
    # only where that is positive.
    assert sol("ABS(z) + z = a + 4*#i", ("z",), context=context) == [
        "z = IF(a > 0, a/2 - 8/a + 4*#i)"
    ]


def test_a_system_nobody_can_solve_falls_back_to_its_own_residuals():
    """Never "no solutions": failing to solve is different from having no solutions."""
    assert sol("[3^x = x^2, LN(y) = COS(y)]", ("x", "y")) == [
        "3^x - x^2 = 0 AND LN(y) - COS(y) = 0"
    ]


# -- the numeric modes --------------------------------------------------------


def test_approximate_precision_searches_the_interval_it_was_given():
    assert sol("x^2 - 5*x + 6 = 0", context=APPROXIMATE, bounds=("0", "2.5")) == [
        "x = 2"
    ]
    assert sol("x^2 - 5*x + 6 = 0", context=APPROXIMATE, bounds=("10", "20")) == []


def test_a_numeric_root_is_shown_to_the_precision_digits():
    assert sol("x^5 - x + 1 = 0", context=APPROXIMATE, bounds=("-10", "10")) == [
        "x = -1.167303978"
    ]


def test_every_real_root_in_the_interval_comes_back_not_just_one():
    """The original returns one root even if the interval has several (`x = 3` for
    `x^2 - 5*x + 6` over `[-10, 10]`). For a polynomial, finding all costs no more."""
    assert sol("x^2 - 5*x + 6 = 0", context=APPROXIMATE, bounds=("-10", "10")) == [
        "x = 2",
        "x = 3",
    ]


INFINITE_BOUNDS = [
    ("COS(x) = x", ("-inf", "inf"), ["x = 0.7390851332"]),
    ("COS(x) = x", ("0", "inf"), ["x = 0.7390851332"]),
    ("#e^x = 3 - x", ("-inf", "inf"), ["x = 0.7920599684"]),
    ("x^2 - 2 = 0", ("-inf", "inf"), ["x = -1.414213562", "x = 1.414213562"]),
    # Interval arithmetic proves that `COS(x) - x` is positive below -5. A search that
    # finds nothing and proves nothing leaves the equation unsolved rather than claiming
    # there is no root: `#e^x` comes ever closer to 0.
    ("COS(x) = x", ("-inf", "-5"), []),
    ("#e^x = 0", ("-inf", "inf"), ["#e^x = 0"]),
]


@pytest.mark.parametrize(("text", "bounds", "expected"), INFINITE_BOUNDS, ids=str)
def test_an_infinite_bound_is_searched_as_far_as_a_search_reaches(
    text, bounds, expected
):
    """The 6.01 changelog allows infinite limits for NSOLVE; here they work for every
    equation. Polynomial roots are found directly; others are searched in a widening
    window, as in Mixed mode."""
    assert sol(text, context=APPROXIMATE, bounds=bounds) == expected


def test_a_value_too_small_for_a_float_is_no_root():
    """`#e^-2000` is 0.0 as a float, and still not zero."""
    assert sol("#e^x = 0", context=APPROXIMATE, bounds=("-2000", "10")) == []


def test_a_multiple_root_in_the_interval_comes_back_once():
    """As in exact mode, `(x - 1)^2` has the single solution 1."""
    assert sol("(x - 1)^2 = 0", context=APPROXIMATE, bounds=("0", "3")) == ["x = 1"]
    assert sol("(x - 1)^2*(x + 2) = 0", context=APPROXIMATE, bounds=("-3", "3")) == [
        "x = -2",
        "x = 1",
    ]
    assert simplify(parse("SOLVE((x - 1)^2 = 0, x, 0, 3)"), EXACT).text == "x = 1"


def test_mixed_precision_searches_without_being_told_where():
    # The manual's example of the search, `3^x = x^2`, is solved exactly, in Lambert W.
    assert sol("SIN(x) = x - 1", context=MIXED) == ["x = 1.934563210"]
    assert sol("COS(x) = x", context=MIXED) == ["x = 0.7390851332"]


def test_approximate_precision_searches_where_a_solution_has_no_name():
    """Derive 4.11: `[z=0.272462]`. The exact solution is in sympy's inverse error
    function, which can't be written; under Approximate the search finds the number. This
    is CALLOPTN.MTH's `STD_DEV`, a SOLVE for the volatility in a Black-Scholes price."""
    assert sol("ERF(z) = 0.3", context=APPROXIMATE) == ["z = 0.2724627147"]
    assert sol("NORMAL(z) = 0.6", context=APPROXIMATE) == ["z = 0.2533471031"]
    assert sol(
        "47.5614*ERF(0.353553*z - 0.0353553/z) + 50*ERF(0.353553*z + 0.0353553/z)"
        " = 8.01207",
        context=APPROXIMATE,
    ) == ["z = 0.2000003997"]
    assert sol("ERF(z) = 0.3") == ["10*ERF(z) = 3"]


POLES = [
    # Derive 4.11: `[z=0.284708]`. Each is undefined at 0, a point of the scan, and has
    # its root between 0 and the next point.
    ("ATAN(z - 0.1/z) + ATAN(z + 0.1/z) = 0.5", ["z = 0.2847079663"]),
    (
        "47.5614*ERF(0.353553*z - 0.0353553/z) + 50*ERF(0.353553*z + 0.0353553/z)"
        " - 8.01207 = 0",
        ["z = 0.2000003997"],
    ),
    # `ATAN(z) + ATAN(1/z)` is `pi/2` or `-pi/2`.
    ("ATAN(z) + ATAN(1/z) = 1", []),
]


@pytest.mark.parametrize(("text", "expected"), POLES, ids=str)
def test_a_root_beside_a_discontinuity_is_found(text, expected):
    """The manual: "Even if the equation is discontinuous in the interval [...] the soLve
    command usually finds a solution if one exists in the interval"."""
    assert sol(text, ("z",), APPROXIMATE, ("-10", "10")) == expected


def test_mixed_precision_solves_exactly_where_it_can():
    assert sol("x^2 - 5*x + 6 = 0", context=MIXED) == ["x = 2", "x = 3"]


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=lambda c: str(c.precision))
def test_a_complex_solution_is_approximated_and_not_decided(context):
    """Although the solve variable is real, a complex solution is not answered `false`:
    it is approximated from the exact solution."""
    assert sol("x^2 + 3 = 0", context=context) == [
        "x = 1.732050807*#i",
        "x = -1.732050807*#i",
    ]
    assert sol("x^3 - x + 5 = 0", context=context) == [
        "x = -1.904160859",
        "x = 0.9520804295 + 1.311248044*#i",
        "x = 0.9520804295 - 1.311248044*#i",
    ]
    assert simplify(parse("SOLVE(x^2 + 3 = 0, x)"), context).text == (
        "x = 1.732050807*#i OR x = -1.732050807*#i"
    )


# -- domains ------------------------------------------------------------------


def test_a_declared_domain_does_not_filter_the_solutions():
    """As the manual states, a declaration affects how answers simplify, not which
    answers are wanted. Solutions are always sought over the complexes."""
    state = ParseState()
    name, domain = domain_of_node(parse("x :epsilon Real", state))
    context = Context(domains={name: domain})
    assert sol("x^2 + 1", context=context) == ["x = #i", "x = -#i"]


# -- the promises -------------------------------------------------------------

# Every kind of node the parser produces. None may raise; the result doesn't matter.
TOTAL = [
    "x",
    "?",
    "1/0",
    "INT(#e^(x^2), x)",
    "DIF(F(x)^3, x)",
    "LIM(SIN(x)/x, x, 0)",
    "SUM(k^2, k, 1, n)",
    "SOLVE(x^2 = 2, x)",
    "SOLVE(x^2 + 1 = 0, x, Real)",
    "SOLVE(x^2 + 1 = 0, Real)",
    "SOLVE(x^2 + 1 = 0, x, Reals)",
    "IF(x > 0, x, -x)",
    "x :epsilon Real [0, inf)",
    "F(y) := y^2 - 1",
    "[[1, 2], [3, 4]]",
    "x > 1 AND x < 3",
    "#e^(#i*pi)",
    "(x^2 - 1)^(1/3)",
    "RANDOM(5)",
    "x^2 - 1 = y^2 - 1",
    "[1, 2, 3]",
    "[]",
    "2 = 2",
]


@pytest.mark.parametrize("text", TOTAL, ids=str)
@pytest.mark.parametrize(
    "context", [EXACT, APPROXIMATE, MIXED], ids=lambda c: str(c.precision)
)
def test_solving_never_raises(text, context):
    bounds = None if context is not APPROXIMATE else (parse("-10"), parse("10"))
    solve(parse(text), context, (), bounds)


DISJUNCTIONS = [
    # What `SOLVE` gives is solved again into one entry per solution, in the order of an
    # equation's.
    ("SOLVE(8*x^3 - 9*x^2 = 0, x)", (), ["x = 0", "x = 9/8"]),
    ("x = 1 OR x^2 = 4", (), ["x = -2", "x = 1", "x = 2"]),
    # Values and ranges of one variable are listed along the line, as an inequality's.
    ("x > 3 OR x = 1", (), ["x = 1", "x > 3"]),
    ("x = 5 OR x < 3", (), ["x < 3", "x = 5"]),
    ("(x = 1 AND y = 2) OR (x = 3 AND y = 4)", (), ["x = 1 AND y = 2", "x = 3 AND y = 4"]),
    # A solution under conditions is a solution under them each.
    ("(x = -2 OR x = 2) AND a = b", ("x",), ["x = -2 AND a = b", "x = 2 AND a = b"]),
    # One that holds is every value; one that fails, none.
    ("x^2 = 4 OR 1 < 2", ("x",), ["x = @1"]),
    ("SOLVE(x^2 + 1 = 0, x, Real)", ("x",), []),
]


@pytest.mark.parametrize(("text", "variables", "expected"), DISJUNCTIONS, ids=str)
def test_a_disjunction_is_solved_disjunct_by_disjunct(text, variables, expected):
    assert sol(text, variables) == expected


def test_a_variable_the_expression_does_not_hold_is_solved_by_a_condition_on_the_rest():
    # Every `w` solves it once `x^2 = 4`, so "no solutions" would be wrong; a false
    # equation has none.
    assert sol("x^2 - 4", ("w",)) == ["x^2 = 4"]
    assert sol("v = 2*u + 1", ("y",)) == ["2*u - v = -1"]
    assert sol("1 = 2", ("y",)) == []


# -- SOLVE as an authored function --------------------------------------------
#
# `SOLVE(u, x)` answers with a Boolean expression equivalent to `u`: one disjunct per
# solution, `true` when every value is a solution and `false` when none is. The order
# of the solutions is the engine's, so answers are compared as sets of disjuncts.


def named(value):
    """A test id: the input, and not the set of answers, whose order varies."""
    return value if isinstance(value, str) else "-"


def words():
    """Word mode, case-sensitive, so names like `Ieff` are read and written as typed."""
    state = ParseState()
    state.input_mode = InputMode.WORD
    state.case_mode = CaseMode.SENSITIVE
    return state


def simp(text, context=EXACT, state=None):
    return simplify(parse(text, state or words()), context).text


def disjuncts(text, context=EXACT, state=None):
    """The disjuncts of what `text` simplifies to, as a set."""
    return set(simp(text, context, state).split(" OR "))


def elements(text, context=EXACT):
    """The elements of the vector `text` simplifies to, as a set."""
    answer = simp(text, context)
    assert answer.startswith("[") and answer.endswith("]"), answer
    inner = answer[1:-1]
    parts, depth, current = [], 0, ""
    for char in inner:
        depth += char in "(["
        depth -= char in ")]"
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    return set(parts)


ANSWERS = [
    # The 6.1 help's examples.
    ("SOLVE(x^2 - 1 = 0, x)", {"x = -1", "x = 1"}),
    ("SOLVE(x^3 + x^2 + x + 1, x)", {"x = -#i", "x = #i", "x = -1"}),
    ("SOLVE(x^3 + x^2 + x + 1, x, Real)", {"x = -1"}),
    ("SOLVE(x = x + 1, x)", {"false"}),
    ("SOLVE(ABS(x - 2) >= 0, x)", {"true"}),
    ("SOLVE(1680 = 48*q, q)", {"q = 35"}),
    ("SOLVE(57120 = p*48 + 35*1680, p)", {"p = -35"}),
    ("SOLVE(x^2 - 4*x + 5, x)", {"x = 2 - #i", "x = 2 + #i"}),
    (
        "SOLVE(x^2 + x/4 + 2 = 0, x)",
        {"x = -1/8 - SQRT(127)*#i/8", "x = -1/8 + SQRT(127)*#i/8"},
    ),
    ("SOLVE(2*x^2 + x + 4 = 0, x, Real)", {"false"}),
    # A system's solution is a conjunction in the order of the variables.
    ("SOLVE(x^2 + y^2 = 2*a^2 AND x - y = 0, [x, y])", {
        "x = -a AND y = -a", "x = a AND y = a"
    }),
    ("SOLVE(4*x + y = 8 AND 8*x + 3*y = 48, [x, y])", {"x = -6 AND y = 32"}),
    # A Boolean answer is a valid first argument.
    ("SOLVE(SOLVE(x^2 = 4, x), x)", {"x = -2", "x = 2"}),
    ("SOLVE(x^2 - 1 = 0 OR x = 5, x)", {"x = 5", "x = -1", "x = 1"}),
    ("SOLVE(x*EXP(x) = 1, x)", {"x = LAMBERTW(1)", "x = LAMBERTW(1, @n1)"}),
    ("SOLVE(LN(x) + LN(x - 1) = LN(6), x)", {"x = 3"}),
    ("SOLVE(ABS(x) = x, x)", {"x >= 0"}),
    # Like the command, the head sees the divisions in the equation as written.
    ("SOLVE((x^2 - 1)/(x - 1) = 2, x)", {"false"}),
    ("SOLVE(x^2/x = 0, x)", {"false"}),
    ("SOLVE(z + 5.95897 + 0.00759*#i, z)", {"z = -595897/100000 - 759*#i/100000"}),
]


@pytest.mark.parametrize(("text", "expected"), ANSWERS, ids=named)
def test_solve_answers_with_a_disjunction_of_solutions(text, expected):
    assert disjuncts(text) == expected


def test_a_solution_of_a_trigonometric_system_is_rationalized():
    # Reuleaux.dfw (Derive User Group Newsletter 108), as Derive gives it.
    text = (
        "SOLVE(x = -a*COS(t) - SQRT(3)*a*SIN(t) + a AND y = SQRT(3)*a*COS(t)"
        " + a*SIN(t) - a, [y, t])"
    )
    assert disjuncts(text) == {
        "y = -SQRT(-x^2 + 2*a*x + 3*a^2)/2 - SQRT(3)*x/2 + (SQRT(3) - 2)*a/2 AND t ="
        " 2*ATAN((SQRT(-x^2 + 2*a*x + 3*a^2) + SQRT(3)*a)/(2*a - x))",
        "y = SQRT(-x^2 + 2*a*x + 3*a^2)/2 - SQRT(3)*x/2 + (SQRT(3) - 2)*a/2 AND t ="
        " 2*ATAN((SQRT(3)*a - SQRT(-x^2 + 2*a*x + 3*a^2))/(2*a - x))",
    }


def test_a_solution_of_a_system_follows_the_order_of_the_variables():
    assert simp("SOLVE([x + y = 3, x - y = 1], [y, x])") == "[y = 1 AND x = 2]"
    assert simp("SOLVE([a*x + b*y = 3, a*y + c*z = 4, c*y + a*z = 0], [z, x, y])") == (
        "[z = -4*c/(a^2 - c^2) AND x = (3*a^2 - 4*a*b - 3*c^2)/(a*(a^2 - c^2))"
        " AND y = 4*a/(a^2 - c^2)]"
    )


ONE_ARGUMENT = [
    # Without a variable, a relation is decided.
    ("SOLVE(3 = 3)", "true"),
    ('SOLVE("abc" = "abc")', "true"),
    ("SOLVE(97 > 1)", "true"),
    ("SOLVE(MOD(2^(10^100 + 8), 10^100 + 9) = 1)", "false"),
    # Otherwise it is solved for all its variables, in the variable order.
    ("SOLVE(x^2 = 1)", "x = -1 OR x = 1"),
    ("SOLVE(x + y = 3 AND x - y = 1)", "x = 2 AND y = 1"),
    ("VECTOR(SOLVE(x^2 - 8*x = -15), x, 1, 5)", "[false, false, true, false, true]"),
]


@pytest.mark.parametrize(("text", "expected"), ONE_ARGUMENT, ids=str)
def test_solve_of_one_argument_solves_for_every_variable(text, expected):
    assert simp(text, state=word_mode()) == expected


VECTORS = [
    # A vector of relations gives the vector of the disjuncts.
    ("SOLVE([x^2 - 1 = 0], x)", {"x = -1", "x = 1"}),
    ("SOLVE([x^2 - x - 6], x)", {"x = 3", "x = -2"}),
    ("SOLVE([x^2 + y^2 = 2*a^2, x - y = 0], [x, y])", {
        "x = a AND y = a", "x = -a AND y = -a"
    }),
    ("SOLVE([2*x + 3*y = 7, 4*x - 7*y = 1], [x, y])", {"x = 2 AND y = 1"}),
    (
        "SOLVE([[19*x + 18*y + 61 = 0], [10*x + 4*y - 50 = 0], [36*x - 49*y - 1131 = 0],"
        " [17*x - 2*y - 217 = 0], [38*x - 11*y - 583 = 0]], [x, y])",
        {"x = 11 AND y = -15"},
    ),
    (
        "SOLVE([a = 0, a/8 - SQRT(127)*b/8 = -2], [a, b], Real)",
        {"a = 0 AND b = 16*SQRT(127)/127"},
    ),
    ("SOLVE([a - 1, b - 2], [a, b])", {"a = 1 AND b = 2"}),
    # A vector of variables inside the vector, as a utility file passes its unknowns, is
    # solved for in its order rather than the order of the names.
    ("SOLVE([c = 1, b = 2, a = 3], [[c, b, a]])", {"c = 1 AND b = 2 AND a = 3"}),
    (
        "SOLVE([@8 = 1, @9 = 2, @10 = 3], [[@8, @9, @10]])",
        {"@8 = 1 AND @9 = 2 AND @10 = 3"},
    ),
    ("[SOLVE([w = 1], w), SOLVE([w = 2], w)]`", {"[w = 1, w = 2]"}),
]


@pytest.mark.parametrize(("text", "expected"), VECTORS, ids=named)
def test_a_vector_of_relations_solves_to_a_vector(text, expected):
    assert elements(text) == expected


def test_a_vector_without_solutions_is_empty():
    assert simp("SOLVE([x = x + 1], x)") == "[]"
    assert simp("SOLVE([x + y = 1, 2 = 3], [x, y])") == "[]"
    assert simp("SOLVE([x + 3*y = 1, 2*x + 6*y = 3], [x, y])") == "[]"
    assert simp("SOLVE([x = x], x)") == "[true]"


def test_a_variable_with_a_value_is_solved_for_as_a_variable():
    """Naming a variable with a value as the variable to solve for solves for the
    variable, which is then not replaced by its value in the equation."""
    state = words()
    context = Context(
        assignments={"d1": parse("(a1*e2 - a2*e1)/(e2 - a2)", state), "x": parse("3")}
    )
    text = "SOLVE(0 - a2 = (e2 - a2)/(e1 - a1)*(d1 - a1), d1)"
    assert simp(text, context, state) == "d1 = (a2*e1 - a1*e2)/(a2 - e2)"
    assert simp("SOLVE(x^2 = 9, x)", context, state) == "x = -3 OR x = 3"
    assert simp("SOLUTIONS(x^2 = 9, x)", context, state) == "[-3, 3]"
    assert simp("x^2", context, state) == "9"


def test_a_name_holding_the_variables_names_them():
    state = words()
    context = Context(assignments={"vars1": parse("[x, y]", state)})
    assert simp("SOLVE([x + y = 3, x - y = 1], vars1)", context, state) == (
        "[x = 2 AND y = 1]"
    )


def test_one_equation_in_several_variables_is_solved_factor_by_factor():
    assert disjuncts("SOLVE(2*xo*(yo^2 - b^2), [xo, yo], Real)") == {
        "xo = 0",
        "yo = -b",
        "yo = b",
    }
    assert disjuncts("SOLVE(2*yo*(xo^2 - a^2), [xo, yo], Real)") == {
        "xo = -a",
        "xo = a",
        "yo = 0",
    }
    # A factor in two of the variables stays an equation.
    assert simp("SOLVE(x + y = 3, [x, y])") == "x + y = 3"


def test_a_chained_relation_is_the_conjunction_of_its_links():
    # The link without the solve variable is a condition every solution carries.
    text = "SOLVE(2*x*SIN(theta) + 2*y*COS(theta) = 3*SIN(2*theta) = 0, y)"
    assert simp(text) == "y = 3*SIN(theta) - x*TAN(theta) AND SIN(2*theta) = 0"


def test_a_chain_an_operand_computed_is_the_conjunction_of_its_links():
    """`DIF` of an equation is the equation of the derivatives, so `DIF(v = h^2, h) = 0`
    is the chain `0 = 2*h = 0`."""
    assert simp("SOLVE(DIF(v = h^2, h) = 0, h)") == "h = 0"
    assert simp("SOLUTIONS(DIF(v = h^2, h) = 0, h)") == "[0]"
    assert simp("SOLVE(DIF(v = h^2 - 2*h, h) = 1, h)") == "false"


def test_an_equation_without_the_variables_is_a_condition_on_the_solutions():
    """Such an equation is neither dropped nor taken for "no solutions": the solutions
    hold where it does. One decided false leaves none."""
    assert simp("SOLVE([x + y = 1, a = 0], [x, y])") == "[x + y = 1 AND a = 0]"
    assert simp("SOLVE(x^2 = 4 AND a = b, x)") == "(x = -2 OR x = 2) AND a = b"
    assert simp("SOLVE(x = x AND a = b, x)") == "a = b"
    assert simp("SOLUTIONS(x = 2 AND a = b, x)") == "[IF(a = b, 2)]"


SHARED_CONDITIONS = [
    # Derive 4.11 states a condition every solution shares once, `(x = 2 OR x = -2) AND
    # a = b`; the solutions keep this engine's order.
    ("SOLVE(x^2 = 4 AND a > 0, x)", "(x = -2 OR x = 2) AND a > 0"),
    ("SOLVE(x^2 > 4 AND a = b, x)", "(x < -2 OR x > 2) AND a = b"),
    ("SOLVE(4 < x^2 AND x^2 < 9 AND a = b, x)", "(-3 < x < -2 OR 2 < x < 3) AND a = b"),
    ("SOLVE(x^2 = 4 AND a = b AND c > 0, x)", "(x = -2 OR x = 2) AND a = b AND c > 0"),
    ("SOLVE((x - 1)*(x^5 + x + 3) = 0 AND a = b, x)", "(x^5 + x = -3 OR x = 1) AND a = b"),
    ("SOLVE(a*x^2 = a AND b = c, x)", "(x = -1 OR x = 1 OR a = 0) AND b = c"),
    (
        "SOLVE(x^2 + y^2 = 2 AND x = y AND a = b, [x, y])",
        "(x = -1 AND y = -1 OR x = 1 AND y = 1) AND a = b",
    ),
    # Solutions under the same conditions are one group, whichever conjunction of the
    # first argument they come from, in the order they have without the conditions,
    # `x = 3 OR x = -2 OR x = 2`.
    ("SOLVE((x^2 = 4 OR x = 3) AND a = b, x)", "(x = -2 OR x = 2 OR x = 3) AND a = b"),
    # A condition only some solutions share is stated for those.
    ("SOLVE(x^2 = 4 AND a = b OR x = 3, x)", "(x = -2 OR x = 2) AND a = b OR x = 3"),
    (
        "SOLVE(x^2 = 4 AND a = b OR x^2 = 9 AND c = d, x)",
        "(x = -2 OR x = 2) AND a = b OR (x = -3 OR x = 3) AND c = d",
    ),
    # A single solution keeps its conditions beside it, its equations in order.
    ("SOLVE(x = 2 AND a = b, x)", "x = 2 AND a = b"),
    ("SOLVE(x + y = 3 AND x - y = 1 AND a = b, [x, y])", "x = 2 AND y = 1 AND a = b"),
    ("SOLVE(x^2 /= 4 AND a = b, x)", "x /= -2 AND x /= 2 AND a = b"),
    # The answer is equivalent to the first argument, and reads back as it is written.
    ("SOLVE(SOLVE(x^2 = 4 AND a = b, x), x)", "(x = -2 OR x = 2) AND a = b"),
    ("(x = -2 OR x = 2) AND a = b", "(x = -2 OR x = 2) AND a = b"),
]


@pytest.mark.parametrize(("text", "expected"), SHARED_CONDITIONS, ids=str)
def test_a_condition_the_solutions_share_is_stated_once(text, expected):
    assert simp(text) == expected


def test_a_factored_answer_keeps_one_solution_per_element_and_listing():
    """The vector form has one element per solution and SOLUTIONS one value each, the
    condition with each."""
    assert elements("SOLVE([x^2 = 4, a = b], x)") == {
        "x = 2 AND a = b",
        "x = -2 AND a = b",
    }
    assert simp("SOLUTIONS(x^2 = 4 AND a = b, x)") == "[IF(a = b, -2), IF(a = b, 2)]"
    assert simp("SOLUTIONS(SOLVE(x^2 = 4 AND a = b, x), x)") == (
        "[IF(a = b, -2), IF(a = b, 2)]"
    )
    assert simp("SOLUTIONS(x^2 + y^2 = 2 AND x = y AND a = b, [x, y])") == (
        "[[IF(a = b, -1), IF(a = b, -1)], [IF(a = b, 1), IF(a = b, 1)]]"
    )
    # A free value under a condition is listed as it is without one.
    assert simp("SOLUTIONS(x + y = 1, [x, y])") == "[[@1, 1 - @1]]"
    assert simp("SOLUTIONS(x + y = 1 AND a = b, [x, y])") == (
        "[[IF(a = b, @1), IF(a = b, 1 - @1)]]"
    )


def test_the_sides_of_a_factored_answer_are_the_solutions_and_the_conditions():
    assert simp("LHS(SOLVE(x^2 = 4 AND a = b, x))") == "x = -2 OR x = 2"
    assert simp("RHS(SOLVE(x^2 = 4 AND a = b, x))") == "a = b"


def test_conditioned_angles_are_shown_in_the_angle_unit():
    assert simp("SOLVE(SIN(x) = 1/2 AND a = b, x)", DEGREES) == (
        "(x = @n1*360 DEG + 30 DEG OR x = @n1*360 DEG + 150 DEG) AND a = b"
    )


BOUNDED_CONDITIONS = [
    # A solution under a condition is inside or outside the bounds as it is without it.
    ("SOLVE(x^2 = 4 AND a = b, x, 1, 3)", "x = 2 AND a = b"),
    ("SOLVE(x^2 = 4 AND a = b, x, 3, 5)", "false"),
    ("SOLVE(x^2 = 4 AND a = b AND c > 0, x, -3, 0)", "x = -2 AND a = b AND c > 0"),
    ("SOLVE([x^2 = 4, a = b], x, 1, 3)", "[x = 2 AND a = b]"),
    ("SOLUTIONS(x^2 = 4 AND a = b, x, 1, 3)", "[IF(a = b, 2)]"),
    ("SOLUTIONS(x^2 = 4 AND a = b, x, 3, 5)", "[]"),
    # One not known to be inside holds where it is, besides the condition, and one
    # that is inside for no value of the parameters is no solution: `-SQRT(a)` is
    # never in `[1, 2]`.
    (
        "SOLVE(x^2 = a AND a > 0, x, 1, 2)",
        "x = SQRT(a) AND 1 <= SQRT(a) AND SQRT(a) <= 2 AND a > 0",
    ),
    (
        "SOLUTIONS(x^2 = a AND a > 0, x, 1, 2)",
        "[IF(a > 0 AND SQRT(a) >= 1 AND SQRT(a) <= 2, SQRT(a))]",
    ),
    # So does one under a condition the solver found.
    ("SOLVE(x = a AND x = b, x, 0, 1)", "x = a AND 0 <= a <= 1 AND a - b = 0"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED_CONDITIONS, ids=str)
def test_bounds_apply_to_solutions_under_conditions(text, expected):
    assert simp(text) == expected


BOUNDED_EVERYTHING = [
    # Without bounds every value is a solution; with them, every value in them is.
    ("SOLVE(x = x, x)", "true"),
    ("SOLVE(x = x, x, 1, 3)", "1 <= x <= 3"),
    ("SOLVE(x + 1 = 1 + x, x, 1, 3)", "1 <= x <= 3"),
    ("SOLVE(x/x = 1, x, 1, 3)", "1 <= x <= 3"),
    ("SOLVE(SIN(x)^2 + COS(x)^2 = 1, x, 0, 1)", "0 <= x <= 1"),
    ("SOLVE(x = x, x, SQRT(2), pi)", "SQRT(2) <= x <= pi"),
    ("SOLVE([x = x], x, 1, 3)", "[1 <= x <= 3]"),
    # An inequality that holds everywhere.
    ("SOLVE(x^2 + 1 > 0, x, 1, 3)", "1 <= x <= 3"),
    ("SOLVE(x^2 >= 0, x, 1, 3)", "1 <= x <= 3"),
    # Every other solution found is one of these.
    ("SOLVE(x^2 = 4 OR x = x, x, 1, 3)", "1 <= x <= 3"),
    # An infinite bound bounds nothing, and bounds that meet hold one value.
    ("SOLVE(x = x, x, -inf, 3)", "x <= 3"),
    ("SOLVE(x = x, x, -inf, inf)", "true"),
    ("SOLVE(x = x, x, 1, 1)", "x = 1"),
    ("SOLVE(x = x, x, 3, 1)", "false"),
    # Under a condition on the parameters, every value in the bounds is a solution
    # where the condition holds.
    ("SOLVE(x = x AND a = b, x)", "a = b"),
    ("SOLVE(x = x AND a = b, x, 1, 3)", "1 <= x <= 3 AND a = b"),
    ("SOLVE([x = x, a = b], x, 1, 3)", "[1 <= x <= 3 AND a = b]"),
    # A vector lists no interval of values, so `SOLUTIONS` stays as written, but
    # without bounds every value under a condition is an arbitrary one under it.
    ("SOLUTIONS(x = x, x)", "[@1]"),
    ("SOLUTIONS(x = x, x, 1, 3)", "SOLUTIONS(true, x, 1, 3)"),
    ("SOLUTIONS(x = x, x, 1, 1)", "[1]"),
    ("SOLUTIONS(x = x AND a = b, x)", "[IF(a = b, @1)]"),
    ("SOLUTIONS(x = x AND a = b, x, 1, 3)", "SOLUTIONS(a = b, x, 1, 3)"),
    # A condition in none of the variables is solved by every value where it holds.
    ("SOLVE(a = b, x, 1, 3)", "1 <= x <= 3 AND a = b"),
    ("SOLVE(a = b OR x = 2, x, 1, 3)", "1 <= x <= 3 AND a = b OR x = 2"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED_EVERYTHING, ids=str)
def test_every_value_in_the_bounds_solves_an_identity(text, expected):
    assert simp(text) == expected


NUMERIC_DECIDED = [
    # An identity is answered as SOLVE and SOLUTIONS answer it.
    ("NSOLVE(x = x, x)", "true"),
    ("NSOLVE(x + 1 = 1 + x, x, Real)", "true"),
    ("NSOLVE(SIN(x)^2 + COS(x)^2 = 1, x)", "true"),
    ("NSOLVE(x = x, x, 1, 3)", "1 <= x <= 3"),
    ("NSOLVE(x = x, x, -inf, 3)", "x <= 3"),
    ("NSOLVE(x = x, x, -inf, inf)", "true"),
    ("NSOLUTIONS(x = x, x)", "[@1]"),
    ("NSOLUTIONS(x = x, x, 1, 3)", "NSOLUTIONS(true, x, 1, 3)"),
    # In its bounds the equation is decided before it is searched.
    ("NSOLVE(1/(x - 1/3) = 0, x, 0, 1)", "false"),
    ("NSOLUTIONS(1/(x - 1/3) = 0, x, 0, 1)", "[]"),
]


@pytest.mark.parametrize(("text", "expected"), NUMERIC_DECIDED, ids=str)
def test_nsolve_of_a_decided_equation_answers_without_a_search(text, expected):
    assert simp(text) == expected


#: Solutions under conditions on the parameters, in answers a second Simplify keeps. A
#: condition in none of the variables is solved by every value of them where it holds,
#: and a solution under conditions that hold for no value of the parameters is none:
#: `-SQRT(a)` is never in `[1, 2]`.
SETTLED_CONDITIONS = [
    ("SOLVE(a = b, x)", "a = b"),
    ("SOLUTIONS(a = b, x)", "[IF(a = b, @1)]"),
    ("SOLUTIONS(a > b, x)", "[IF(a > b, @1)]"),
    ("SOLUTIONS(a = b, [x, y])", "[[IF(a = b, @1), IF(a = b, @2)]]"),
    ("SOLUTIONS(a = b OR x = 2, x)", "[2, IF(a = b, @1)]"),
    ("SOLUTIONS(a = b, x, 1, 1)", "[IF(a = b, 1)]"),
    ("SOLUTIONS(1 = 2, x, 1, 3)", "[]"),
    # Every value in the bounds is a solution there, which no vector lists.
    ("SOLUTIONS(a = b, x, 1, 3)", "SOLUTIONS(a = b, x, 1, 3)"),
    ("SOLUTIONS(a = b OR x = 2, x, 1, 3)", "SOLUTIONS(a = b OR x = 2, x, 1, 3)"),
    ("SOLUTIONS(x^2 = a, x, 1, 2)", "[IF(SQRT(a) >= 1 AND SQRT(a) <= 2, SQRT(a))]"),
    (
        "SOLUTIONS(x^2 = a, x, -2, -1)",
        "[IF(SQRT(a) >= 1 AND SQRT(a) <= 2, -SQRT(a))]",
    ),
    (
        "SOLUTIONS(x^2 = a AND a > 0, x, 1, 2)",
        "[IF(a > 0 AND SQRT(a) >= 1 AND SQRT(a) <= 2, SQRT(a))]",
    ),
    ("SOLUTIONS(x^2 = a AND a < 0, x, 1, 2)", "[]"),
    ("SOLUTIONS(x^2 = 4 AND SQRT(a) <= -1 AND SQRT(a) >= -5, x)", "[]"),
]


@pytest.mark.parametrize(("text", "expected"), SETTLED_CONDITIONS, ids=str)
def test_solutions_under_conditions_are_settled_at_once(text, expected):
    once = simp(text)
    assert once == expected
    assert simp(once) == once


BOUNDED_RANGES = [
    ("SOLVE(x^2 > 4, x, 0, 5)", "2 < x <= 5"),
    ("SOLVE(x^2 > 4, x, -5, 5)", "-5 <= x < -2 OR 2 < x <= 5"),
    ("SOLVE(x^2 > 4, x, -1, 1)", "false"),
    ("SOLVE(x^2 > 4, x, 0, inf)", "x > 2"),
    ("SOLVE(x > 0, x, 1, 3)", "1 <= x <= 3"),
    ("SOLVE(x^2 > 2, x, 0, 5)", "SQRT(2) < x <= 5"),
    ("SOLVE(x^5 + x > 3, x, 0, 2)", "ROOT_OF(x^5 + x - 3, x, 0) < x <= 2"),
    ("SOLVE(x /= 2, x, 0, 5)", "0 <= x < 2 OR 2 < x <= 5"),
    ("SOLVE([x^2 > 4], x, 0, 5)", "[2 < x <= 5]"),
    # A range cut to a single value is that solution.
    ("SOLVE(x^2 >= 4, x, 0, 2)", "x = 2"),
    ("SOLUTIONS(x^2 >= 4, x, 0, 2)", "[2]"),
    ("SOLVE(x^2 > 4 AND a = b, x, 0, 5)", "2 < x <= 5 AND a = b"),
    # A range with an end at a parameter holds where it is inside the bounds.
    ("SOLVE(x > a, x, 0, 5)", "x > a AND 0 <= x <= 5"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED_RANGES, ids=str)
def test_bounds_cut_a_range_of_solutions(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize("context", [EXACT, APPROXIMATE], ids=["Exact", "Approximate"])
def test_solve_command_bounds_an_identity_and_a_range(context):
    def bounded(text, bounds):
        return sol(text, context=context, bounds=bounds)

    assert sol("x = x", context=context) == ["x = @1"]
    assert bounded("x = x", ("1", "3")) == ["1 <= x <= 3"]
    assert bounded("x + 1 = 1 + x", ("1", "3")) == ["1 <= x <= 3"]
    assert bounded("x/x = 1", ("1", "3")) == ["1 <= x <= 3"]
    assert bounded("x^2 + 1 > 0", ("1", "3")) == ["1 <= x <= 3"]
    assert bounded("x = x", ("-inf", "inf")) == ["x = @1"]
    assert bounded("x^2 > 4", ("0", "5")) == ["2 < x <= 5"]
    assert bounded("x^2 > 4", ("-1", "1")) == []
    assert bounded("x^2 >= 4", ("0", "2")) == ["x = 2"]
    assert bounded("x /= 2", ("0", "5")) == ["0 <= x < 2", "2 < x <= 5"]
    assert bounded("x > a", ("0", "5")) == ["x > a AND 0 <= x <= 5"]


def test_bounds_search_an_unsolved_equation_under_conditions():
    assert simp("SOLVE(x^5 + x + 3 = 0, x, -2, 0)", APPROXIMATE) == "x = -1.132997565"
    assert simp("SOLVE(x^5 + x + 3 = 0 AND a = b, x, -2, 0)", APPROXIMATE) == (
        "x = -1.132997565 AND a = b"
    )


SOLVED_UNDER_CONDITIONS = [
    # soLve writes each solution on its own line, with the conditions as given, as
    # SOLVE does.
    ("x^2 = 4 AND a = b", ("x",), ["x = -2 AND a = b", "x = 2 AND a = b"]),
    ("x^2 = 4 AND a > 0", ("x",), ["x = -2 AND a > 0", "x = 2 AND a > 0"]),
    ("x^2 = a AND a > 0", ("x",), ["x = -SQRT(a) AND a > 0", "x = SQRT(a) AND a > 0"]),
    ("x^2 > 4 AND a > 0", ("x",), ["x > 2 AND a > 0", "x < -2 AND a > 0"]),
    (
        "x^2 = 4 AND a = b AND c > 0",
        ("x",),
        ["x = -2 AND a = b AND c > 0", "x = 2 AND a = b AND c > 0"],
    ),
    ("x > 1 AND a = b AND c > 0", ("x",), ["x > 1 AND a = b AND c > 0"]),
    ("x + y = 3 AND x - y = 1 AND a > 0", ("x", "y"), ["x = 2 AND y = 1 AND a > 0"]),
    # A condition decided is dropped, or leaves no solution.
    ("x^2 = 4 AND 2 < 3", ("x",), ["x = -2", "x = 2"]),
    ("x^2 = 4 AND 2 < 1", ("x",), []),
    # A condition the solver finds is written as an unsolved equation.
    ("x = a AND x = b", ("x",), ["x = a AND a - b = 0"]),
]


@pytest.mark.parametrize(("text", "variables", "expected"), SOLVED_UNDER_CONDITIONS)
def test_solve_command_solves_under_conditions(text, variables, expected):
    assert sol(text, variables) == expected


def test_solve_command_bounds_the_equation_beside_conditions():
    bounds = ("1", "3")
    assert sol("x^2 = 4", ("x",), APPROXIMATE, bounds) == ["x = 2"]
    assert sol("x^2 = 4 AND a = b", ("x",), APPROXIMATE, bounds) == ["x = 2 AND a = b"]
    assert sol("x^2 = 4 AND a > 0", ("x",), APPROXIMATE, bounds) == ["x = 2 AND a > 0"]


# A call matching none of SOLVE's forms stays as written; ignoring a misspelled domain
# would answer a different question.
STANDING = [
    # A third argument that isn't a domain.
    "SOLVE(x^2 = 1, x, reals)",
    "SOLVE(x^2 = 1, x, imaginary)",
    "SOLVE(x^2 = 1, x, 5)",
    "SOLVE(x^2 = -1, x, y)",
    # More than four arguments.
    "SOLVE(x^2 = 1, x, -2, 2, 3)",
    # A domain word where the variable belongs.
    "SOLVE(x^2 = 1, Real)",
    "SOLVE(x^2 = 1, Complex)",
    # Something other than a variable to solve for.
    "SOLVE(x^2 = 4, 3)",
    "SOLVE(x^2 = 4, [x, x])",
    "SOLVE(x^2 = 4, [])",
    # Bounds that aren't numbers.
    "SOLVE(x^2 = 4, x, a, 10)",
    # A set of equations has no order to solve them in.
    "SOLVE({x = 1, y = 2}, [x, y])",
]


def word_mode():
    state = ParseState()
    state.input_mode = InputMode.WORD
    return state


@pytest.mark.parametrize("text", STANDING, ids=str)
@pytest.mark.parametrize(
    "context", [EXACT, APPROXIMATE, MIXED], ids=lambda c: str(c.precision)
)
def test_a_solve_head_of_no_form_stands_as_written(text, context):
    state = word_mode()
    answer = simplify(parse(text, state), context).text
    assert answer == text
    assert simplify(parse(answer, state), context).text == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DIMENSION(SOLVE(x^2 = 1, x, Reals))", "DIM(SOLVE(x^2 = 1, x, reals))"),
        ("RHS(SOLVE(x^2 = 1, x, Reals))", "SOLVE(x^2 = 1, x, reals)"),
        ("(SOLVE(x^2 = 1, x, Reals)) SUB 1", "(SOLVE(x^2 = 1, x, reals)) SUB 1"),
    ],
    ids=str,
)
def test_a_standing_solve_head_is_taken_as_the_call_it_is(text, expected):
    """As with an unevaluated `RATE`, `RHS` of a non-relation is the thing itself."""
    assert simplify(parse(text, word_mode()), EXACT).text == expected


def test_an_assigned_third_argument_is_read_for_its_value():
    """The head sees the assigned value: a name assigned a number is not a domain, but
    one assigned a domain word is that domain."""
    state = ParseState()
    number = Context(assignments={"y": parse("3", state)})
    assert simplify(parse("SOLVE(x^2 = -1, x, y)", state), number).text == (
        "SOLVE(x^2 = -1, x, 3)"
    )
    word = Context(assignments={"y": parse("Real", state)})
    assert simplify(parse("SOLVE(x^2 = -1, x, y)", state), word).text == "false"


# -- the sides of an answer --------------------------------------------------------


SIDES = [
    # The operands count in the order they are written.
    ("RHS(x = 2 - #i OR x = 2 + #i)", "x = 2 + #i"),
    ("RHS(RHS(x = 2 - #i OR x = 2 + #i))", "2 + #i"),
    ("LHS(x = 2 - #i OR x = 2 + #i)", "x = 2 - #i"),
    ("LHS(x = 3 OR x = 1 OR x = 2)", "x = 3"),
    ("RHS(x = 1 OR x = 2 OR x = 3)", "x = 2 OR x = 3"),
    ("RHS(p = 1/6 AND q = 3/4 AND s = 4)", "q = 3/4 AND s = 4"),
    ("RHS(q = 3/4 AND s = 4)", "s = 4"),
    # One solution is an equation, as in Derive 3 and 4.
    ("RHS(SOLVE(1680 = 48*q, q))", "35"),
    ("RHS(SOLVE(p = 1/6 AND q = 3/4 AND s = 4, [p, q, s]))", "q = 3/4 AND s = 4"),
    # A vector of solutions distributes.
    ("RHS(SOLVE([x^2 - 5*x + 6 = 0], x))", "[2, 3]"),
    # A disjunction has no elements to select, and the selection that stands may be an
    # equation, so its sides stand too.
    ("RHS((SOLVE(x^2 = 4, x)) SUB 1)", "RHS((x = -2 OR x = 2) SUB 1)"),
    ("LHS(ELEMENT(x = 2 OR x = -2, 1))", "LHS(ELEMENT(x = 2 OR x = -2, 1))"),
]


@pytest.mark.parametrize(("text", "expected"), SIDES, ids=str)
def test_the_sides_of_a_logical_answer_are_its_first_operand_and_the_rest(
    text, expected
):
    assert simp(text) == expected


def test_a_logical_answer_is_not_a_vector_of_solutions():
    """Derive 6 broke the Derive 3 idioms: SOLUTIONS replaces them."""
    assert simp("DIMENSION(SOLVE(x^2 - 4, x))") == "DIM(x = -2 OR x = 2)"
    assert simp("DIMENSION(SOLUTIONS(x^2 - 4, x))") == "2"
    assert simp("DIMENSION(SOLUTIONS(x = x + 1, x))") == "0"
    assert simp("(SOLUTIONS(x^2 - 4, x)) SUB 1") == "-2"


def test_a_conjunction_indexes_its_conjuncts_and_a_disjunction_does_not():
    """A system's solution is a conjunction of one equation per variable, in the order
    of the variables, and `SUB` picks one; the solutions of a disjunction are not
    indexed (`SOLUTIONS` lists them)."""
    assert simp("(x = 6 AND y = 9/2) SUB 1") == "x = 6"
    assert simp("(SOLVE([z + x = 3, z - x = 1], [z, x])) SUB 1 SUB 2") == "x = 1"
    assert simp("LHS((SOLVE([z + x = 3, z - x = 1], [z, x])) SUB 1)") == "z = 2"
    assert simp("(x = 6 AND y = 9/2) SUB 3") == "(x = 6 AND y = 9/2) SUB 3"
    assert simp("(x = 1 OR x = 2) SUB 1") == "(x = 1 OR x = 2) SUB 1"


# -- conditions on parameters ----------------------------------------------------


CONDITIONS = [
    # A factor free of the variable adds the condition under which every value solves
    # the equation.
    (
        "SOLVE(Ieff^2*R*T = Imax^2*R*T/2, Ieff)",
        {"Ieff = -SQRT(2)*Imax/2", "Ieff = SQRT(2)*Imax/2", "R = 0", "T = 0"},
    ),
    ("SOLVE((U0/(RI + RL))^2*RL = U0^2/(4*RI), RL)", {"RL = RI", "U0^2/RI = 0"}),
    ("SOLVE(-t*(c*(t + 5) + 10) = t^2 - 5*t, c)", {"c = -1", "t = -5", "t = 0"}),
    ("SOLVE(r*t*(3*b - v)/(3*(v - b)^3), v)", {"v = 3*b", "r = 0", "t = 0"}),
    # Nothing else makes a condition: not a coefficient, nor a denominator.
    ("SOLVE(a*x + b = 0, x)", {"x = -b/a"}),
    ("SOLVE(2*P/Ub = Ub/(2*Rc), Rc)", {"Rc = Ub^2/(4*P)"}),
    ("SOLVE(U0^2 - 4*PLmax*RI = 0, PLmax)", {"PLmax = U0^2/(4*RI)"}),
    ("SOLVE((x^4 - x^2 + y - 1)/x^4 = 0, y)", {"y = -x^4 + x^2 + 1"}),
    ("SOLVE((z + 10*t)/(t*(t + 5)) = c, z)", {"z = t*(c*(t + 5) - 10)"}),
    ("SOLVE(r^2*SIN(phi)^2 = r^3*COS(phi)^3/(a - r*COS(phi)), r)", {
        "r = a*SIN(phi)^2/COS(phi)", "r = 0"
    }),
    # Without the variable, the relation is the answer, or its truth value.
    ("SOLVE(a = 0, x)", {"a = 0"}),
    ("SOLVE(5, x)", {"false"}),
    ("SOLVE(0, [x, y])", {"true"}),
    ("SOLVE(x - x = 0, [x, y])", {"true"}),
    ("SOLVE([0 = 0, 0 = 0], [x, y])", {"[true]"}),
    ("SOLVE(SUBST(x^2*y - x - y + 1, x, 1), y)", {"true"}),
    ("SOLVE(SUBST(x^2*y - x - y + 1, x, 0), y)", {"y = 1"}),
    ("SOLVE(SUBST(x*(y^2 - 1) - y + 1, x, 1), y)", {"y = 1", "y = 0"}),
    # Undefined points and infinity are no solutions.
    ("SOLVE(x/(2*x - 8) + (x - 6)/(x - 4) = 3, x)", {"false"}),
    ("SOLVE(x/(2*x - 8) + (x - 6)/(x - 4) = 3/2, x)", {"true"}),
    ("SOLVE(x + 1 + 1/(x - 2) = 3 + 1/(x - 2), x)", {"false"}),
    ("SOLVE((x - 1)/(x^2 - 1) = 0, x)", {"false"}),
    ("SOLVE(1/x = 0, x)", {"false"}),
    (
        "SOLVE(DIF(1000*(x - 1)/((101*x - 100)*(100*x - 99)), x), x)",
        {"x = 1 - SQRT(101)/1010", "x = SQRT(101)/1010 + 1"},
    ),
]


@pytest.mark.parametrize(("text", "expected"), CONDITIONS, ids=named)
def test_a_factor_without_the_variable_is_a_condition_on_the_parameters(
    text, expected
):
    assert disjuncts(text) == expected


#: Conditions on the parameters as Derive 6.10 writes them, but where noted. A condition
#: the user wrote keeps its form, rearranged as a relation below the top level is; one in
#: one parameter is solved where its values can be listed exactly, and a periodic one
#: loses its numeric factor.
WRITTEN_CONDITIONS = [
    ("SOLVE(x = 1 OR a = b, x)", "x = 1 OR a = b"),
    ("SOLVE(x = 1 OR 2*a = 2*b, x)", "x = 1 OR a = b"),
    ("SOLVE(x = 1 OR 2*a + 4 = 2*b, x)", "x = 1 OR a = b - 2"),
    ("SOLVE(x = 1 OR a^2 = b, x)", "x = 1 OR a^2 = b"),
    ("SOLVE(x = 1 OR b = a^2, x)", "x = 1 OR b = a^2"),
    ("SOLVE(x = 1 OR 4 = a*b, x)", "x = 1 OR a*b = 4"),
    ("SOLVE(x = 1 OR a*b = 0, x)", "x = 1 OR a*b = 0"),
    ("SOLVE(x = 1 OR 2*a > 4, x)", "x = 1 OR a > 2"),
    ("SOLVE(x = 1 OR a^2 = 2, x)", "x = 1 OR a = -SQRT(2) OR a = SQRT(2)"),
    ("SOLVE(x = 1 AND 3*a = 0, x)", "x = 1 AND a = 0"),
    # Solved where Derive only rearranges, as the factors of an equation are.
    ("SOLVE(x = 1 OR #e^a = 2, x)", "x = 1 OR a = LN(2)"),
    ("SOLVE(x = 1 OR a^2 - 3*a + 2 = 0, x)", "x = 1 OR a = 1 OR a = 2"),
    ("SOLVE(x = 1 OR a^2 + 1 = 0, x)", "x = 1"),
    ("SOLVE(x = 1 AND a^2 + 1 = 0, x)", "false"),
    ("SOLVE(x = 2*y = 6*SIN(t), x)", "x = 2*y AND y = 3*SIN(t)"),
    ("SOLVE(x = 1 OR 3*SIN(2*t) = 0, x)", "x = 1 OR SIN(2*t) = 0"),
    ("SOLVE(x^2 > 4 AND 2*a > 4, x)", "(x < -2 OR x > 2) AND a > 2"),
]


@pytest.mark.parametrize(("text", "expected"), WRITTEN_CONDITIONS, ids=named)
def test_a_condition_the_user_wrote_keeps_its_form_or_is_solved(text, expected):
    assert simp(text) == expected


#: Conditions computed from the factors of an equation in none of the variables. A
#: factor in one parameter is solved for its real values where that can be done
#: exactly, unlike Derive 6.10 for the last four.
FACTOR_CONDITIONS = [
    ("SOLVE((x - 1)*(a^2 - 2) = 0, x)", "x = 1 OR a = -SQRT(2) OR a = SQRT(2)"),
    ("SOLVE((x - 1)*(a^3 - 2) = 0, x)", "x = 1 OR a = 2^(1/3)"),
    ("SOLVE((x - 1)*LN(a) = 0, x)", "x = 1 OR a = 1"),
    ("SOLVE((x - 1)*(a^2 + 1) = 0, x)", "x = 1"),
    ("SOLVE((x - 1)*(a^5 + a + 3) = 0, x)", "x = 1 OR a^5 + a = -3"),
    ("SOLVE((x - 1)*(2*SIN(a) - 1) = 0, x)", "x = 1 OR 2*SIN(a) = 1"),
    ("SOLVE((x - 1)*(a - b) = 0, x)", "x = 1 OR a - b = 0"),
    ("SOLVE((x - 1)*(#e^a - 2) = 0, x)", "x = 1 OR a = LN(2)"),
    ("SOLVE((x - 1)*(#e^a - 3) = 0, x)", "x = 1 OR a = LN(3)"),
    ("SOLVE((x - 1)*(a^2 - 3*a + 2) = 0, x)", "x = 1 OR a = 1 OR a = 2"),
    (
        "SOLVE((x - 1)*(a^2 - 2)*(b - 3), x)",
        "x = 1 OR a = -SQRT(2) OR a = SQRT(2) OR b = 3",
    ),
]


@pytest.mark.parametrize(("text", "expected"), FACTOR_CONDITIONS, ids=named)
def test_a_factor_in_one_parameter_is_solved_for_it(text, expected):
    assert simp(text) == expected


#: A condition that fixes a parameter to a number is put into the other relations, as
#: in Derive 6.10, which writes the condition with each solution rather than once.
FIXED_PARAMETERS = [
    ("SOLVE(x^2 = a AND a = 4, x)", "(x = -2 OR x = 2) AND a = 4"),
    ("SOLVE(x^2 = a AND a = -4, x)", "(x = 2*#i OR x = -2*#i) AND a = -4"),
    ("SOLVE(x = a + b AND a = 1 AND b = 2, x)", "x = 3 AND a = 1 AND b = 2"),
    (
        "SOLVE(x^2 = a AND a^2 = 4, x)",
        "(x = SQRT(2)*#i OR x = -SQRT(2)*#i) AND a = -2"
        " OR (x = -SQRT(2) OR x = SQRT(2)) AND a = 2",
    ),
    ("SOLVE(x^2 = a AND 2*a = 8, x)", "(x = -2 OR x = 2) AND a = 4"),
    (
        "SOLVE(x^2 = 4 AND a^2 = 2, x)",
        "(x = -2 OR x = 2) AND a = -SQRT(2) OR (x = -2 OR x = 2) AND a = SQRT(2)",
    ),
    ("SOLVE(x > a AND a = 4 AND b > a, x)", "x > 4 AND a = 4 AND b > 4"),
    ("SOLVE(x^2 = a AND a = 4 AND a > 5, x)", "false"),
    ("SOLVE([x + y = a, x - y = 2, a = 4], [x, y])", "[x = 3 AND y = 1 AND a = 4]"),
    # A value that isn't a number fixes nothing.
    ("SOLVE(x^2 > 4 AND a = b, x)", "(x < -2 OR x > 2) AND a = b"),
    ("SOLUTIONS(x^2 = a AND a = 4, x)", "[IF(a = 4, -2), IF(a = 4, 2)]"),
]


@pytest.mark.parametrize(("text", "expected"), FIXED_PARAMETERS, ids=named)
def test_a_condition_that_fixes_a_parameter_is_substituted(text, expected):
    assert simp(text) == expected


def test_a_condition_that_cannot_hold_is_dropped():
    state = ParseState()
    name, domain = domain_of_node(parse("a :epsilon Real (0, inf)", state))
    context = Context(domains={name: domain})
    assert simplify(parse("SOLVE(a*x^2 = a, x)", state), context).text == (
        "x = -1 OR x = 1"
    )
    assert disjuncts("SOLVE(a*x^2 = a, x)") == {"x = -1", "x = 1", "a = 0"}
    # A factorial has no zeros, as a factor of the parameters or of the variable.
    assert simp("SOLVE(n!*(k - n*t) = 0, k)") == "k = n*t"
    assert simp("SOLVE(n!/(k!*(n - k)!)*(k - n*t) = 0, k)") == "k = n*t"


#: Conditions on the parameters where the rest of the equation is undefined. Every value
#: solves the equation under its condition only where the equation is defined: 0/0 is no
#: solution, though the limit there may be 0.
UNDEFINED_CONDITIONS = [
    ("SOLVE(a*x/(#e^a - 1) = 0, x)", "x = 0"),
    ("SOLVE(a*x/SIN(a) = 0, x)", "x = 0"),
    ("SOLVE(a*(x - 1)/(#e^a - 1) = 0, x)", "x = 1"),
    ("SOLVE(a*LN(a)*x = 0, x)", "x = 0 OR a = 1"),
    ("SOLVE(a*b*x/(#e^a - 1) = 0, x)", "x = 0 OR b = 0"),
    ("SOLVE((a - b)*x/(#e^a - #e^b) = 0, x)", "x = 0"),
    ("SOLVE((a^2 - 2)*x/(#e^(a^2) - #e^2) = 0, x)", "x = 0"),
    # A divisor in the variable too may vanish for every value of it.
    ("SOLVE(a*x/(SIN(a)*x + a) = 0, x)", "x = 0"),
    ("SOLVE(a*x*y/(#e^a - 1) = 0, [x, y])", "x = 0 OR y = 0"),
    # The Planck radiation law's maximum (DUG newsletter 115, Heugl_problem2.dfw):
    # Derive 6 offers `c^2*h/(k*t) = 0`, where the exponent is 0 and its denominator 0.
    (
        "SOLVE(c^2*h*(#e^(c*h/(k*t*λ))*(c*h - 5*k*t*λ) + 5*k*t*λ)"
        "/(k*t*λ^7*(#e^(c*h/(k*t*λ)) - 1)^2) = 0, λ)",
        "#e^(c*h/(k*t*lambda))*(c*h - 5*k*t*lambda) + 5*k*t*lambda = 0",
    ),
    # Defined where the condition holds: the divisor is -1 there, or vanishes at a
    # single value of the variable. A zero of the factor where the rest is undefined is
    # left out.
    ("SOLVE(a*x/(a - 1) = 0, x)", "x = 0 OR a = 0"),
    ("SOLVE(a*x/(a + 1) = 0, x)", "x = 0 OR a = 0"),
    ("SOLVE(a*x/(a^2 + 1) = 0, x)", "x = 0 OR a = 0"),
    ("SOLVE((a - 1)*x/(a - 2) = 0, x)", "x = 0 OR a = 1"),
    ("SOLVE((a^2 - 1)*x/(a - 1) = 0, x)", "x = 0 OR a = -1"),
    ("SOLVE(a*x/(x - a) = 0, x)", "x = 0 OR a = 0"),
    ("SOLVE(SIN(a)*x/(x - a) = 0, x)", "x = 0 OR SIN(a) = 0"),
    ("SOLVE((a^2 - 2)*x/(a - 1) = 0, x)", "x = 0 OR a = -SQRT(2) OR a = SQRT(2)"),
    # A divisor in the parameters of the factors is left to them.
    ("SOLVE(a*b*x/(a - 1) = 0, x)", "x = 0 OR a = 0 OR b = 0"),
    # A divisor in another parameter is undefined at some points where a factor
    # vanishes, so the coefficient stays unsolved, its number left out, as in Derive
    # 6.10; a divisor that can't vanish doesn't count.
    ("SOLVE(a*x/(b - 1) = 0, x)", "x = 0 OR a/(b - 1) = 0"),
    ("SOLVE(a^2*x/(b - 1) = 0, x)", "x = 0 OR a^2/(b - 1) = 0"),
    ("SOLVE(2*a^2*x/(b - 1)^3 = 0, x)", "x = 0 OR a^2/(b - 1)^3 = 0"),
    ("SOLVE(a*x/(#e^a - b) = 0, x)", "x = 0 OR a/(b - #e^a) = 0"),
    ("SOLVE(a*x/(b^2 + 1) = 0, x)", "x = 0 OR a = 0"),
    # A periodic factor over a divisor in its parameter that may vanish stays the
    # quotient, as in Derive 6.10, whether or not their zeros meet.
    ("SOLVE(SIN(a)*x/a = 0, x)", "x = 0 OR SIN(a)/a = 0"),
    ("SOLVE(COS(a)*x/a = 0, x)", "x = 0 OR COS(a)/a = 0"),
    ("SOLVE(SIN(a)*x*y/a = 0, [x, y])", "x = 0 OR y = 0 OR SIN(a)/a = 0"),
    # A coefficient that can't vanish where it is defined gives no condition.
    ("SOLVE(a*x/ABS(a) = 0, x)", "x = 0"),
    ("SOLVE(SIN(a)*x/(a^2 + 1) = 0, x)", "x = 0 OR SIN(a) = 0"),
]


@pytest.mark.parametrize(("text", "expected"), UNDEFINED_CONDITIONS, ids=named)
def test_a_condition_on_the_parameters_holds_where_the_equation_is_defined(
    text, expected
):
    assert simp(text) == expected


def test_a_power_to_a_symbolic_exponent_stays_an_equation():
    """Whether `t^(k - 1)` vanishes depends on its exponent, so it stays as an equation
    beside the other factor's solution, solved for the base's variable or for the
    exponent's."""
    bernstein = "t^(k - 1)*(1 - t)^(-k + n - 1)*(k - n*t)*n!/(k!*(n - k)!)"
    assert simp(f"SOLVE(0 = {bernstein}, t)") == (
        "(1 - t)^(-k + n - 1) = 0 OR t^(k - 1) = 0 OR t = k/n"
    )
    assert simp(f"SOLVE(0 = {bernstein}, k)") == (
        "(1 - t)^(-k + n - 1) = 0 OR t^(k - 1) = 0 OR k = n*t"
    )


def test_solutions_shows_no_conditions():
    assert elements("SOLUTIONS(Ieff^2*R*T = Imax^2*R*T/2, Ieff)") == {
        "-SQRT(2)*Imax/2",
        "SQRT(2)*Imax/2",
    }


# -- equations left unsolved ------------------------------------------------------


UNSOLVED = [
    # The number term goes to the right, with integer coefficients and the first term
    # positive.
    ("SOLVE(x^5 + x + 3 = 0, x)", {"x^5 + x = -3"}),
    (
        "SOLVE(x^5 + 2*x^4 - 3*x^3 + 4*x^2 - 5*x + 6 = 0, x)",
        {"x^5 + 2*x^4 - 3*x^3 + 4*x^2 - 5*x = -6"},
    ),
    ("SOLVE((x - 1)*(x^5 + x + 3) = 0, x)", {"x^5 + x = -3", "x = 1"}),
    ("SOLVE(SIN(x) = 1 - x/6, x)", {"6*SIN(x) + x = 6"}),
    ("SOLVE(1.5*x*COS(x) - SIN(x)/2 = 0, x)", {"3*x*COS(x) - SIN(x) = 0"}),
    ("SOLVE(SIN(x^2) + 2*COS(x) = 1, x, Real)", {"2*COS(x) + SIN(x^2) = 1"}),
    ("SOLVE(TAN(x) = 2*x, x)", {"TAN(x) - 2*x = 0"}),
    (
        "SOLVE(80*(7*p^(17/10) - 225000*p^(2/5) - 2625000)/p^2, p)",
        {"7*p^(17/10) - 225000*p^(2/5) = 2625000"},
    ),
    ("SOLVE(FLOOR(x^2) = 3, x)", {"FLOOR(x^2) = 3"}),
]


@pytest.mark.parametrize(("text", "expected"), UNSOLVED, ids=named)
def test_an_unsolved_equation_is_returned_rearranged(text, expected):
    assert disjuncts(text) == expected


def test_solutions_lists_the_solutions_found_and_drops_what_is_unsolved():
    """`[]` says that no solution was found; programs loop until they get it."""
    assert simp("SOLUTIONS(x^5 + x + 3 = 0, x)") == "[]"
    assert simp("SOLUTIONS(FLOOR(x^2) = 3, x)") == "[]"
    assert simp("SOLUTIONS((x - 1)*(x^5 + x + 3) = 0, x)") == "[1]"


def test_a_linear_congruence_has_derive_s_three_representatives():
    """`MOD(a*x + b, m) = r` holds where `a*x + b` is `r`, `r + m` or `r - m`, with `b`
    reduced modulo `m` first: the values Derive lists (a Caesar cipher worksheet
    decodes with them), ascending. A remainder outside `[0, m)` has none."""
    assert simp("SOLUTIONS(MOD(8*77 + z, 31) + 65 = 65, z)") == "[-58, -27, 4]"
    assert simp("SOLUTIONS(MOD(65*33 + z, 97) + 32 = 65, z)") == "[-75, 22, 119]"
    assert simp("SOLUTIONS(MOD(81*54 + z, 101) + 32 = 65, z)") == "[-99, 2, 103]"
    assert simp("SOLUTIONS(MOD(29*83 + z, 101) + 32 = 65, z)") == "[-152, -51, 50]"
    assert simp("SOLVE(MOD(2*x + 3, 5) = 4, x)") == "x = -2 OR x = 1/2 OR x = 3"
    assert simp("SOLVE(MOD(x, 5) = 7, x)") == "false"


ORDERED_SOLUTIONS = [
    # Real solutions ascending, whatever their form and the order of the factors.
    ("SOLUTIONS(x^5 - 3*x^4 - 33*x^3 + 35*x^2, x)", "[-5, 0, 1, 7]"),
    ("SOLUTIONS(3*x^2 + 44*x + 96, x)", "[-12, -8/3]"),
    ("SOLUTIONS(250*x^3 - 1575*x^2 - 14700*x + 10976, x)", "[-28/5, 7/10, 56/5]"),
    ("SOLUTIONS(x^2 - 1, x)", "[-1, 1]"),
    ("SOLUTIONS(x^2 + 2*x - 4 = 0, x)", "[-SQRT(5) - 1, SQRT(5) - 1]"),
    ("SOLUTIONS(x^4 - 55*x^2 + 450, x)", "[-3*SQRT(5), -SQRT(10), SQRT(10), 3*SQRT(5)]"),
    ("SOLUTIONS(x^4 - 33*x^2 + 90, x)", "[-SQRT(30), -SQRT(3), SQRT(3), SQRT(30)]"),
    (
        "SOLUTIONS((x^2 - 2)*(x^2 - 6*x + 7), x)",
        "[-SQRT(2), SQRT(2), 3 - SQRT(2), SQRT(2) + 3]",
    ),
    (
        "SOLUTIONS((x^2 - 6*x + 7)*(x^2 - 2), x)",
        "[-SQRT(2), SQRT(2), 3 - SQRT(2), SQRT(2) + 3]",
    ),
    (
        "SOLUTIONS((x^2 - 3)*(x^2 - 2*x - 2), x)",
        "[-SQRT(3), 1 - SQRT(3), SQRT(3), SQRT(3) + 1]",
    ),
    (
        "SOLUTIONS((x^2 - 2*x - 1)*(x^2 - 8), x)",
        "[-2*SQRT(2), 1 - SQRT(2), SQRT(2) + 1, 2*SQRT(2)]",
    ),
    ("SOLUTIONS((x^2 - 12)*(x^2 - 5), x)", "[-2*SQRT(3), -SQRT(5), SQRT(5), 2*SQRT(3)]"),
    (
        "SOLUTIONS((x^2 - 2)*(x^2 + 1)*(x^2 - 6*x + 7)*(2*x - 1)*(x + 3), x)",
        "[-3, -SQRT(2), 1/2, SQRT(2), 3 - SQRT(2), SQRT(2) + 3, #i, -#i]",
    ),
    (
        "SOLUTIONS((x^2 - 5)*(x^3 - 2), x)",
        "[-SQRT(5), 2^(1/3), SQRT(5), -2^(1/3)*(1 - SQRT(3)*#i)/2,"
        " -2^(1/3)*(1 + SQRT(3)*#i)/2]",
    ),
    (
        "SOLUTIONS((x^2 - 3)*(x^4 - 2), x)",
        "[-SQRT(3), -2^(1/4), 2^(1/4), SQRT(3), 2^(1/4)*#i, -2^(1/4)*#i]",
    ),
    (
        "SOLUTIONS((x^2 - 5)*(x^4 - 2*x^2 - 1), x)",
        "[-SQRT(5), -SQRT(SQRT(2) + 1), SQRT(SQRT(2) + 1), SQRT(5), "
        "#i*SQRT(SQRT(2) - 1), -#i*SQRT(SQRT(2) - 1)]",
    ),
    (
        "SOLUTIONS((x^2 - 2*x - 1)*(x^2 + 2*x - 1), x)",
        "[-SQRT(2) - 1, 1 - SQRT(2), SQRT(2) - 1, SQRT(2) + 1]",
    ),
    ("SOLUTIONS(x^2 - 2*SQRT(2)*x + 1, x)", "[SQRT(2) - 1, SQRT(2) + 1]"),
    # Reals that agree in more digits than a float holds are ordered exactly.
    (
        "SOLUTIONS((x - 10^20 - SQRT(2))*(x - 10^20 - 141421356237309505/10^17), x)",
        "[SQRT(2) + 100000000000000000000, "
        "2000000000000000000028284271247461901/20000000000000000]",
    ),
    # The three real roots of a cubic written with trigonometric functions.
    (
        "SOLUTIONS(2*z^3 - z^2 - z + 1/4 = 0, z)",
        "[1/6 - SQRT(7)*COS(pi/3 - ACOS(-SQRT(7)/14)/3)/3, "
        "1/6 - SQRT(7)*SIN(pi/6 - ACOS(-SQRT(7)/14)/3)/3, "
        "SQRT(7)*COS(ACOS(-SQRT(7)/14)/3)/3 + 1/6]",
    ),
    ("SOLUTIONS(x^3 - 3*x + 1, x)", "[-2*COS(pi/9), 2*SIN(pi/18), 2*COS(2*pi/9)]"),
    ("SOLUTIONS(x^3 - 3*x - 1, x)", "[-2*COS(2*pi/9), -2*SIN(pi/18), 2*COS(pi/9)]"),
    (
        "SOLUTIONS(x^3 + 3*x^2 - 3, x)",
        "[-2*COS(2*pi/9) - 1, -2*SIN(pi/18) - 1, 2*COS(pi/9) - 1]",
    ),
    # Then the numbers that are not real, by their real part, then by the size of their
    # imaginary part, of a conjugate pair the one with the positive imaginary part first.
    ("SOLUTIONS(x^2 - 4*x + 5, x)", "[2 + #i, 2 - #i]"),
    ("SOLUTIONS(x^4 + 4*x^2 + 3 = 0, x)", "[#i, -#i, SQRT(3)*#i, -SQRT(3)*#i]"),
    ("SOLUTIONS((x^2 + 2*x + 5)*(x^2 + 1), x)", "[-1 + 2*#i, -1 - 2*#i, #i, -#i]"),
    ("SOLUTIONS((x^2 + 1)*(x^2 + 2*x + 2), x)", "[-1 + #i, -1 - #i, #i, -#i]"),
    (
        "SOLUTIONS((x^2 + x + 1)*(x^2 + 1), x)",
        "[-1/2 + SQRT(3)*#i/2, -1/2 - SQRT(3)*#i/2, #i, -#i]",
    ),
    (
        "SOLUTIONS((x^2 - 2*x + 5)*(x^2 + 2*x + 2), x)",
        "[-1 + #i, -1 - #i, 1 + 2*#i, 1 - 2*#i]",
    ),
    (
        "SOLUTIONS((x^2 + 2*x + 2)*(x^2 - 2*x + 2), x)",
        "[-1 + #i, -1 - #i, 1 + #i, 1 - #i]",
    ),
    (
        "SOLUTIONS((x^2 + 2*x + 2)*(x^2 + 2*x + 5), x)",
        "[-1 + #i, -1 - #i, -1 + 2*#i, -1 - 2*#i]",
    ),
    (
        "SOLUTIONS((x - 1)*(x^2 + 2*x + 2)*(x^2 + 3), x)",
        "[1, -1 + #i, -1 - #i, SQRT(3)*#i, -SQRT(3)*#i]",
    ),
    # Then the symbolic solutions, by the names of their variables in alphabetical
    # order, then those of one form `r + k*u` by `r`, then by `k`, the two signs of a
    # radical together, the one with it subtracted first.
    ("SOLUTIONS((2*x - 1)*(x^2 - 2)*(x - a), x)", "[-SQRT(2), 1/2, SQRT(2), a]"),
    ("SOLUTIONS((x^2 + 1)*(x - a), x)", "[#i, -#i, a]"),
    ("SOLUTIONS((x^2 + 1)*(x^2 - a)*(x - 1), x)", "[1, #i, -#i, -SQRT(a), SQRT(a)]"),
    ("SOLUTIONS((x - a)*(x - b)*(x - c), x)", "[a, b, c]"),
    ("SOLUTIONS((x - c)*(x - a), x)", "[a, c]"),
    ("SOLUTIONS((x - a)*(x - b)*(x + 1), x)", "[-1, a, b]"),
    ("SOLUTIONS((x - a*b)*(x - b), x)", "[a*b, b]"),
    ("SOLUTIONS((x - a*c)*(x - b*c), x)", "[a*c, b*c]"),
    ("SOLUTIONS((x - a - c)*(x - b), x)", "[a + c, b]"),
    ("SOLUTIONS((x - c)*(x - b - c), x)", "[b + c, c]"),
    ("SOLUTIONS((x - 2*a)*(x - b), x)", "[2*a, b]"),
    ("SOLUTIONS((x - b)*(x - a - 1), x)", "[a + 1, b]"),
    ("SOLUTIONS((x - a)*(x + a)*(x - 2*a), x)", "[-a, a, 2*a]"),
    ("SOLUTIONS((x + 2*a)*(x - a - 1)*(x - a), x)", "[-2*a, a, a + 1]"),
    ("SOLUTIONS(x^2 - 2*a*x + a^2 - 1, x)", "[a - 1, a + 1]"),
    ("SOLUTIONS((x - a + 2)*(x - a - 3)*(x - a), x)", "[a - 2, a, a + 3]"),
    ("SOLUTIONS((x^2 - a)*(x^2 - b), x)", "[-SQRT(a), SQRT(a), -SQRT(b), SQRT(b)]"),
    (
        "SOLUTIONS(x^2 + b*x + c, x)",
        "[-SQRT(b^2 - 4*c)/2 - b/2, SQRT(b^2 - 4*c)/2 - b/2]",
    ),
    ("SOLUTIONS(COS(x) = a, x)", "[2*pi*@n1 - ACOS(a), ACOS(a) + 2*pi*@n1]"),
    # SOLVE lists its solutions in the same order.
    ("SOLVE(x^5 - 3*x^4 - 33*x^3 + 35*x^2, x)", "x = -5 OR x = 0 OR x = 1 OR x = 7"),
    (
        "SOLVE(x^3 - 3*x + 1 = 0, x)",
        "x = -2*COS(pi/9) OR x = 2*SIN(pi/18) OR x = 2*COS(2*pi/9)",
    ),
    ("SOLVE(x^2 - 4*x + 5, x)", "x = 2 + #i OR x = 2 - #i"),
    (
        "SOLVE((x^2 - 2*x - 1)*(x^2 + 2*x - 1) = 0, x)",
        "x = -SQRT(2) - 1 OR x = 1 - SQRT(2) OR x = SQRT(2) - 1 OR x = SQRT(2) + 1",
    ),
    (
        "SOLVE(x + 2*x = c + x*x, x)",
        "x = 3/2 - SQRT(9 - 4*c)/2 OR x = SQRT(9 - 4*c)/2 + 3/2",
    ),
    ("LHS(SOLVE(x^2 - 4*x + 5, x))", "x = 2 + #i"),
    ("RHS(SOLVE(x^2 - 4*x + 5, x))", "x = 2 - #i"),
    ("RHS(RHS(SOLVE(x^2 - 4*x + 5, x)))", "2 - #i"),
    # A system's solutions in the order of their values, variable by variable.
    (
        "SOLUTIONS((x - m)^2 + y^2 = (r + d)^2 AND x = d, [x, y])",
        "[[d, -SQRT(2*d*(m + r) - m^2 + r^2)], [d, SQRT(2*d*(m + r) - m^2 + r^2)]]",
    ),
    (
        "SOLUTIONS(x^2 + y^2 = 5 AND x*y = 2, [x, y])",
        "[[-2, -1], [-1, -2], [1, 2], [2, 1]]",
    ),
    (
        "SOLVE(x^2 + y^2 = 5 AND x*y = 2, [x, y])",
        "x = -2 AND y = -1 OR x = -1 AND y = -2 OR x = 1 AND y = 2 OR x = 2 AND y = 1",
    ),
]


@pytest.mark.parametrize(("text", "expected"), ORDERED_SOLUTIONS, ids=named)
def test_solutions_come_in_order(text, expected):
    """Programs take the k-th solution (`(SOLUTIONS(...)) SUB 2`, `RHS(SOLVE(...))`),
    so the order is part of the answer: `SOLUTIONS` and `SOLVE` list the solutions in
    one order, the reals ascending (see `solving._ordered`)."""
    assert simp(text) == expected


ORDERED_DISJUNCTS = [
    # The 6.1 online help, "Solving Equations and Inequalities Algebraically".
    ("SOLVE(ABS(ABS(2*x + 1) - 5) > 2, x)", "x < -4 OR -2 < x < 1 OR x > 3"),
    # Ranges from several conjunctions go along the real line too.
    ("SOLVE(2*x + 3 > 8 OR 2*x + 1 < 5, x)", "x < 2 OR x > 5/2"),
    # Conditions on the parameters come after the solutions, as Derive 6.10 saved them
    # in the DUG worksheets 14/scheuer3.dfw and 77/A Wronskian calculation
    # question.dfw.
    (
        "SOLVE(Ieff^2*R*T = Imax^2*R*T/2, Ieff)",
        "Ieff = -SQRT(2)*Imax/2 OR Ieff = SQRT(2)*Imax/2 OR R = 0 OR T = 0",
    ),
    ("SOLVE(-t*(c*(t + 5) + 10) = t^2 - 5*t, c)", "c = -1 OR t = -5 OR t = 0"),
    # An equation left unsolved comes before the solutions (13/flat_function.dfw,
    # 132/Magda_2.dfw, 115/Heugl_problem2.dfw).
    ("SOLVE((x - 1)*(x^5 + x + 3) = 0, x)", "x^5 + x = -3 OR x = 1"),
    # Solved factor by factor, the solutions of the first variable come first, as
    # Derive 5.04 saved them in 46/beispiel2.dfw, those of each variable in order.
    ("SOLVE(2*xo*(yo^2 - b^2), [xo, yo], Real)", "xo = 0 OR yo = -b OR yo = b"),
    ("SOLVE(2*yo*(xo^2 - a^2), [xo, yo], Real)", "xo = -a OR xo = a OR yo = 0"),
]


@pytest.mark.parametrize(("text", "expected"), ORDERED_DISJUNCTS, ids=named)
def test_solve_lists_each_kind_of_disjunct_in_its_place(text, expected):
    """Equations left unsolved, then the solutions, in the order of `SOLUTIONS`, then
    the ranges along the real line, then the conditions on the parameters."""
    assert simp(text) == expected


# -- inequalities ---------------------------------------------------------------


INEQUALITY_ANSWERS = [
    ("SOLVE(ABS(ABS(2*x + 1) - 5) > 2, x)", {"x < -4", "-2 < x < 1", "x > 3"}),
    (
        "SOLVE(-2*v^2 + 2*v + 1 >= 0, v)",
        {"1/2 - SQRT(3)/2 <= v <= SQRT(3)/2 + 1/2"},
    ),
    ("SOLVE(2*SQRT(2)*v + 1 >= 0, v)", {"v >= -SQRT(2)/4"}),
    ("SOLVE(-10/3 <= -30/k <= -3/3, k)", {"9 <= k <= 30"}),
    ("SOLVE(-10/3 <= -30/k <= -3/2, k)", {"9 <= k <= 20"}),
    ("SOLVE(3*x + 5 > 29, x)", {"x > 8"}),
    ("SOLVE(2*x + 1 < 5 OR 2*x + 3 > 8, x)", {"x < 2", "x > 5/2"}),
    ("SOLVE(-2*x + 3*y <= 7, x)", {"x >= 3*y/2 - 7/2"}),
    ("SOLVE(x > 1 AND x < 3, x)", {"1 < x < 3"}),
    ("SOLVE(x^2 <= 0, x)", {"x = 0"}),
    ("SOLVE(x^2 < 0, x)", {"false"}),
    ("SOLVE(x^2 >= 0, x)", {"true"}),
    ("SOLVE(x^2 /= 4, x)", {"x /= -2 AND x /= 2"}),
    ("SOLVE(x^2 < 4, x)", {"-2 < x < 2"}),
]


@pytest.mark.parametrize(("text", "expected"), INEQUALITY_ANSWERS, ids=named)
def test_an_inequality_solves_to_intervals(text, expected):
    assert disjuncts(text) == expected


def test_solutions_of_an_inequality_lists_points_only():
    assert simp("SOLUTIONS(x > 8, x)") == "SOLUTIONS(x > 8, x)"
    assert simp("SOLUTIONS(x^2 <= 0, x)") == "[0]"
    assert simp("SOLUTIONS(ABS(x - 2) >= 0, x)") == "[@1]"


# -- domains and bounds -----------------------------------------------------------
#
# `SOLVE(u, x, Real)`, Derive 6's third argument, keeps solutions without an imaginary
# component. Solutions known to have one are dropped, and one that is real for some
# values of the parameters only is written under the condition that it is.

REAL = [
    ("SOLVE(x^3 + x^2 + x + 1, x, Real)", {"x = -1"}),
    (
        "SOLVE(x^3 + 3*x + 1 = 0, x, Real)",
        {"x = 2^(2/3)*((SQRT(5) - 1)^(1/3) - (SQRT(5) + 1)^(1/3))/2"},
    ),
    ("SOLVE(x^2 - 4, x, Real)", {"x = -2", "x = 2"}),
    ("SOLVE(x^2 + 1 = 0, x, Real)", {"false"}),
    # A family of complex values is dropped; one with a real representative stays.
    ("SOLVE(EXP(x) = -2, x, Real)", {"false"}),
    ("SOLVE(EXP(x) = 2, x, Real)", {"x = LN(2)"}),
    # A solution with a parameter is real where the parameter allows.
    ("SOLVE(x^2 = a, x, Real)", {"x = IF(a >= 0, -SQRT(a))", "x = IF(a >= 0, SQRT(a))"}),
    # Answers that aren't values are not filtered: an identity, a range, and an
    # unsolved equation.
    ("SOLVE(x = x, x, Real)", {"true"}),
    ("SOLVE(x^2 < 4, x, Real)", {"-2 < x < 2"}),
    ("SOLVE(COS(x) = x, x, Real)", {"COS(x) - x = 0"}),
    # A system's solution is filtered as a whole.
    (
        "SOLVE([x^2 + y^2 = 2, x - y = 0], [x, y], Real)",
        {"[x = -1 AND y = -1, x = 1 AND y = 1]"},
    ),
    ("SOLVE([x + y = #i, x - y = 0], [x, y], Real)", {"[]"}),
    # Complex is the default domain and filters nothing.
    ("SOLVE(x^2 + 1 = 0, x, Complex)", {"x = #i", "x = -#i"}),
    ("SOLVE(x^3 - 2*x^2 + x - 2, x, Real)", {"x = 2"}),
    ("SOLVE(x^4 - 4 = 0, x, Real)", {"x = -SQRT(2)", "x = SQRT(2)"}),
]


@pytest.mark.parametrize(("text", "expected"), REAL, ids=named)
def test_real_asks_for_the_solutions_without_an_imaginary_component(text, expected):
    assert disjuncts(text) == expected


def test_nsolve_finds_the_root_of_a_real_function_written_with_the_imaginary_unit():
    """`#i*(LN(x + #i) - LN(x - #i))` is `-2*ATAN(1/x)` for a positive `x`. The logarithms
    cancel to rounding, which gives the value an imaginary part past its last digit."""
    assert simp("NSOLVE(#i*(LN(x + #i) - LN(x - #i)) = -1, x)") == "x = 1.830487721"
    assert simp("APPROX(COT(1/2))") == "1.830487721"


def test_a_real_root_written_through_the_imaginary_unit_is_kept():
    """Ferrari's radicals write this quartic's four real roots with `#i` terms that
    cancel, which doesn't make them imaginary."""
    text = "SOLUTIONS(x^4 - 4*x^2 + x + 1 = 0, x, Real)"
    answer = simplify(parse(text), EXACT)
    assert "#i" in answer.text
    assert simplify(parse(f"DIMENSION({text})"), EXACT).text == "4"


def test_real_filters_complex_roots_however_they_are_written():
    assert simp("SOLVE(x^4 + x + 1 = 0, x, Real)") == "false"


#: A solution over the reals that is real for some values of the parameters only is
#: written under the condition that it is, which holds at exactly those values, an end
#: included where the solution is real there. Derive 6.1 writes no condition, giving
#: `x = -SQRT(a) OR x = SQRT(a)` for `SOLVE(x^2 = a, x, Real)`; the TI-Nspire states it.
REAL_WHERE = [
    ("SOLVE(x^2 = a, x, Real)", "x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))"),
    ("SOLUTIONS(x^2 = a, x, Real)", "[IF(a >= 0, -SQRT(a)), IF(a >= 0, SQRT(a))]"),
    ("SOLVE(x^4 = a, x, Real)", "x = IF(a >= 0, -a^(1/4)) OR x = IF(a >= 0, a^(1/4))"),
    ("SOLVE(x^2 = -a, x, Real)", "x = IF(a <= 0, -SQRT(-a)) OR x = IF(a <= 0, SQRT(-a))"),
    (
        "SOLVE(x^2 + a*x + 1 = 0, x, Real)",
        "x = IF(a <= -2 OR a >= 2, -SQRT(a^2 - 4)/2 - a/2)"
        " OR x = IF(a <= -2 OR a >= 2, SQRT(a^2 - 4)/2 - a/2)",
    ),
    (
        "SOLVE(x^2 = LN(a), x, Real)",
        "x = IF(a >= 1, -SQRT(LN(a))) OR x = IF(a >= 1, SQRT(LN(a)))",
    ),
    # Of the cube roots, the principal one is real for `a >= 0`, the one at an angle
    # of `2*pi/3` from it for `a <= 0`, where it is the real cube root, and the third
    # only at 0, where it is the first.
    ("SOLVE(x^3 = a, x, Real)", "x = IF(a >= 0, a^(1/3)) OR x = IF(a <= 0, -(-a)^(1/3))"),
    ("SOLUTIONS(x^3 = a, x, Real)", "[IF(a >= 0, a^(1/3)), IF(a <= 0, -(-a)^(1/3))]"),
    ("SOLVE(x^5 = a, x, Real)", "x = IF(a >= 0, a^(1/5)) OR x = IF(a <= 0, -(-a)^(1/5))"),
    # `#i*a` is real only where it is 0.
    ("SOLVE(x^2 + a^2 = 0, x, Real)", "x = IF(a = 0, 0)"),
    # A family is real or not as its offset is.
    (
        "SOLVE(SIN(x) = a, x, Real)",
        "x = IF(-1 <= a <= 1, ASIN(a) + 2*pi*@n1)"
        " OR x = IF(-1 <= a <= 1, -ASIN(a) + 2*pi*@n1 + pi)",
    ),
    (
        "SOLUTIONS(SIN(x) = a, x, Real)",
        "[IF(-1 <= a <= 1, ASIN(a) + 2*pi*@n1),"
        " IF(-1 <= a <= 1, -ASIN(a) + 2*pi*@n1 + pi)]",
    ),
    (
        "SOLVE(COS(x) = a, x, Real)",
        "x = IF(-1 <= a <= 1, 2*pi*@n1 - ACOS(a))"
        " OR x = IF(-1 <= a <= 1, ACOS(a) + 2*pi*@n1)",
    ),
    (
        "SOLVE(SIN(x)^2 = a, x, Real)",
        "x = IF(0 <= a <= 1, pi*@n1 - ASIN(SQRT(a)))"
        " OR x = IF(0 <= a <= 1, ASIN(SQRT(a)) + pi*@n1)",
    ),
    ("SOLVE(TAN(x) = a, x, Real)", "x = ATAN(a) + pi*@n1"),
    ("SOLVE(TAN(x) = SQRT(a), x, Real)", "x = IF(a >= 0, ATAN(SQRT(a)) + pi*@n1)"),
    ("SOLVE(TANH(x) = a, x, Real)", "x = IF(-1 < a < 1, LN(-(a + 1)/(a - 1))/2)"),
    # A step `2*#i*pi/k` is nonzero wherever it is defined, so only the member at 0
    # may be real.
    ("SOLVE(#e^(k*x) = a, x, Real)", "x = IF(a > 0, LN(a)/k)"),
    ("SOLVE(#e^(k*t) = 2, t, Real)", "t = LN(2)/k"),
    ("SOLVE(#e^(k^2*x) = a, x, Real)", "x = IF(a > 0, LN(a)/k^2)"),
    ("SOLVE(#e^(k*x) = a, x)", "x = LN(a)/k + 2*#i*pi*@n1/k"),
    # So is a step `2*#i*pi*k`, which is 0 only where the equation is undefined.
    ("SOLVE(#e^(x/k) = a, x, Real)", "x = IF(a > 0, k*LN(a))"),
    ("SOLVE(#e^(-x/k) = a, x, Real)", "x = IF(a > 0, -k*LN(a))"),
    ("SOLVE(#e^(x/k) = a, x)", "x = k*LN(a) + 2*#i*pi*@n1*k"),
    # A value that is real where a parameter makes it 0 is real there only where the
    # equation is defined: none of these is at `k = 0`, while `x^2 = a*b^2` is solved
    # by 0 at `b = 0` below.
    ("SOLVE(x/k = SQRT(a), x, Real)", "x = IF(a >= 0, SQRT(a)*k)"),
    (
        "SOLVE(x^2/k^2 = a, x, Real)",
        "x = IF(a >= 0, -SQRT(a)*k) OR x = IF(a >= 0, SQRT(a)*k)",
    ),
    (
        "SOLVE(SIN(x/k) = a, x, Real)",
        "x = IF(-1 <= a <= 1, k*ASIN(a) + 2*pi*@n1*k)"
        " OR x = IF(-1 <= a <= 1, -k*ASIN(a) + 2*pi*@n1*k + pi*k)",
    ),
    # A step real wherever it is defined gives the families a solve without Real does.
    (
        "SOLVE(SIN(k*x) = 1/2, x, Real)",
        "x = 2*pi*@n1/k + pi/(6*k) OR x = 2*pi*@n1/k + 5*pi/(6*k)",
    ),
    (
        "SOLVE(SIN(k*x) = a, x, Real)",
        "x = IF(-1 <= a <= 1, ASIN(a)/k + 2*pi*@n1/k)"
        " OR x = IF(-1 <= a <= 1, 2*pi*@n1/k + (pi - ASIN(a))/k)",
    ),
    (
        "SOLUTIONS(SIN(k*x) = a, x, Real)",
        "[IF(-1 <= a <= 1, ASIN(a)/k + 2*pi*@n1/k),"
        " IF(-1 <= a <= 1, -ASIN(a)/k + 2*pi*@n1/k + pi/k)]",
    ),
    ("SOLVE(TAN(k*x) = a, x, Real)", "x = ATAN(a)/k + pi*@n1/k"),
    ("SOLVE(COS(k*x) = 1, x, Real)", "x = 2*pi*@n1/k"),
    (
        "SOLVE(SIN(x/k) = 1/2, x, Real)",
        "x = 2*pi*@n1*k + pi*k/6 OR x = 2*pi*@n1*k + 5*pi*k/6",
    ),
    ("SOLVE(SINH(x) = a, x, Real)", "x = LN(SQRT(a^2 + 1) + a)"),
    # Several parameters: the condition stays as it is.
    (
        "SOLVE(x^2 = a - b, x, Real)",
        "x = IF(a - b >= 0, -SQRT(a - b)) OR x = IF(a - b >= 0, SQRT(a - b))",
    ),
    (
        "SOLVE(x^2 + b*x + c = 0, x, Real)",
        "x = IF(b^2 - 4*c >= 0, -SQRT(b^2 - 4*c)/2 - b/2)"
        " OR x = IF(b^2 - 4*c >= 0, SQRT(b^2 - 4*c)/2 - b/2)",
    ),
    # `SQRT(a)*b` is real where `a >= 0`, and where `b = 0`, whatever `a` is.
    (
        "SOLVE(x^2 = a*b^2, x, Real)",
        "x = IF(a >= 0 OR b = 0, -SQRT(a)*b) OR x = IF(a >= 0 OR b = 0, SQRT(a)*b)",
    ),
    # A family already under a condition on its integer is under both.
    (
        "SOLVE(SIN(x - SQRT(a))/(x - SQRT(a)) = 0, x, Real)",
        "x = IF(@n1 /= 0 AND a >= 0, pi*@n1 + SQRT(a))",
    ),
    # The solutions of factors, and of disjuncts.
    (
        "SOLVE((x^2 - a)*(x - b) = 0, x, Real)",
        "x = b OR x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))",
    ),
    (
        "SOLVE(SIN(x)*(x^2 - a) = 0, x, Real)",
        "x = pi*@n1 OR x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))",
    ),
    (
        "SOLVE(x^2 = a OR #e^x = b, x, Real)",
        "x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a)) OR x = IF(b > 0, LN(b))",
    ),
    # A system's solution is real where all its values are.
    (
        "SOLVE([x^2 = a, y = x], [x, y], Real)",
        "[x = IF(a >= 0, -SQRT(a)) AND y = IF(a >= 0, -SQRT(a)),"
        " x = IF(a >= 0, SQRT(a)) AND y = IF(a >= 0, SQRT(a))]",
    ),
    (
        "SOLUTIONS([x^2 = a, y = x], [x, y], Real)",
        "[[IF(a >= 0, -SQRT(a)), IF(a >= 0, -SQRT(a))],"
        " [IF(a >= 0, SQRT(a)), IF(a >= 0, SQRT(a))]]",
    ),
    (
        "SOLVE([x^2 = a, y^2 = b], [x, y], Real)",
        "[x = IF(a >= 0 AND b >= 0, -SQRT(a)) AND y = IF(a >= 0 AND b >= 0, -SQRT(b)),"
        " x = IF(a >= 0 AND b >= 0, -SQRT(a)) AND y = IF(a >= 0 AND b >= 0, SQRT(b)),"
        " x = IF(a >= 0 AND b >= 0, SQRT(a)) AND y = IF(a >= 0 AND b >= 0, -SQRT(b)),"
        " x = IF(a >= 0 AND b >= 0, SQRT(a)) AND y = IF(a >= 0 AND b >= 0, SQRT(b))]",
    ),
    # Conditions given with the equation that decide the solution's.
    ("SOLVE(x^2 = a AND a > 0, x, Real)", "(x = -SQRT(a) OR x = SQRT(a)) AND a > 0"),
    (
        "SOLUTIONS(x^2 = a AND a > 0, x, Real)",
        "[IF(a > 0, -SQRT(a)), IF(a > 0, SQRT(a))]",
    ),
    ("SOLVE(x^2 = a AND a < 0, x, Real)", "false"),
    (
        "SOLVE(x^2 = a AND a > -1, x, Real)",
        "(x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))) AND a > -1",
    ),
    ("SOLVE(SQRT(x) = a AND a > 0, x)", "x = a^2 AND a > 0"),
    # Bounds that bound nothing ask for the real solutions too.
    (
        "SOLVE(x^2 = a, x, -inf, inf)",
        "x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))",
    ),
    ("SOLUTIONS(x^2 = a, x, -inf, inf)", "[IF(a >= 0, -SQRT(a)), IF(a >= 0, SQRT(a))]"),
    # Without Real nothing is filtered, and a solution real wherever it is defined, or
    # already under its condition, stays as it is.
    ("SOLVE(x^2 = a, x)", "x = -SQRT(a) OR x = SQRT(a)"),
    ("SOLVE(SIN(x) = a, x)", "x = ASIN(a) + 2*pi*@n1 OR x = -ASIN(a) + 2*pi*@n1 + pi"),
    ("SOLVE(SQRT(x) = a, x, Real)", "x = IF(a >= 0, a^2)"),
    ("SOLVE(ASIN(x) = a, x, Real)", "x = IF(-pi/2 <= a <= pi/2, SIN(a))"),
    ("SOLVE(LN(x) = a, x, Real)", "x = #e^a"),
    ("SOLVE(SIN(x) = 2, x, Real)", "false"),
    # A condition that isn't solved for the parameter is stated as it is: `FLOOR(a) - a`
    # is in `(-1, 0]`, so its roots are real where it is 0, at an integer `a`.
    (
        "SOLVE(x^2 = FLOOR(a) - a, x, Real)",
        "x = IF(MOD(-a, -1) >= 0, -SQRT(MOD(-a, -1)))"
        " OR x = IF(MOD(-a, -1) >= 0, SQRT(MOD(-a, -1)))",
    ),
    ("SOLVE(#e^x = FLOOR(a), x, Real)", "x = IF(FLOOR(a) > 0, LN(FLOOR(a)))"),
    (
        "SOLVE(x^2 = a*#e^a - 1, x, Real)",
        "x = IF(a*#e^a >= 1, -SQRT(a*#e^a - 1))"
        " OR x = IF(a*#e^a >= 1, SQRT(a*#e^a - 1))",
    ),
    (
        "SOLVE(x^2 = a + LN(a), x, Real)",
        "x = IF(a > 0 AND LN(a) + a >= 0, -SQRT(LN(a) + a))"
        " OR x = IF(a > 0 AND LN(a) + a >= 0, SQRT(LN(a) + a))",
    ),
    # An odd root of a negative value is the principal one, which isn't real, so a
    # condition with one holds only where its base isn't negative, though sympy solves
    # it as if the root were the real one.
    (
        "SOLVE(x^2 = a^(1/3) + 1, x, Real)",
        "x = IF(a >= 0, -SQRT(a^(1/3) + 1)) OR x = IF(a >= 0, SQRT(a^(1/3) + 1))",
    ),
    ("SOLVE(#e^x = a^(1/3) + 1, x, Real)", "x = IF(a >= 0, LN(a^(1/3) + 1))"),
    (
        "SOLVE(x^2 = a^(1/5) + 1, x, Real)",
        "x = IF(a >= 0, -SQRT(a^(1/5) + 1)) OR x = IF(a >= 0, SQRT(a^(1/5) + 1))",
    ),
    (
        "SOLVE(x^2 = (1 - a)^(1/3) - 1, x, Real)",
        "x = IF(a <= 0, -SQRT((1 - a)^(1/3) - 1))"
        " OR x = IF(a <= 0, SQRT((1 - a)^(1/3) - 1))",
    ),
    (
        "SOLVE(x^2 = a^(1/3), x, Real)",
        "x = IF(a >= 0, -a^(1/6)) OR x = IF(a >= 0, a^(1/6))",
    ),
    (
        "SOLVE(x^2 = (a - 1)^(1/3), x, Real)",
        "x = IF(a >= 1, -(a - 1)^(1/6)) OR x = IF(a >= 1, (a - 1)^(1/6))",
    ),
    (
        "SOLVE(x^2 = a^(1/5) - 2, x, Real)",
        "x = IF(a >= 32, -SQRT(a^(1/5) - 2)) OR x = IF(a >= 32, SQRT(a^(1/5) - 2))",
    ),
    (
        "SOLVE(x^2 = a^(2/3) - 4, x, Real)",
        "x = IF(a >= 8, -SQRT(a^(2/3) - 4)) OR x = IF(a >= 8, SQRT(a^(2/3) - 4))",
    ),
    # `MOD(a, 1)` is never negative.
    ("SOLVE(x^2 = a - FLOOR(a), x, Real)", "x = -SQRT(MOD(a)) OR x = SQRT(MOD(a))"),
    # The forward function is real at a real angle, and SIN and COS at a non-real one
    # on an end of the range too: `ACOS(COSH(t))` is `#i*t` for a positive `t`.
    (
        "SOLVE(ATAN(x)^2 = a, x, Real)",
        "x = IF(0 <= a < pi^2/4, -TAN(SQRT(a))) OR x = IF(0 <= a < pi^2/4, TAN(SQRT(a)))",
    ),
    (
        "SOLVE(ATAN(x)^3 = a, x, Real)",
        "x = IF(0 <= a < pi^3/8, TAN(a^(1/3)))"
        " OR x = IF(-pi^3/8 < a <= 0, -TAN(a^(1/3)/2 - SQRT(3)*#i*a^(1/3)/2))",
    ),
    ("SOLVE(ACOS(x)^2 = a, x, Real)", "x = IF(a <= pi^2, COS(SQRT(a)))"),
    ("SOLVE(ASIN(x) = pi/2 - #i*a, x, Real)", "x = IF(a >= 0, COSH(a))"),
    # A non-real number times a real value is real where that vanishes, stated as it
    # is where its zeros can't be listed, and is 0 there.
    ("SOLVE(x^2 = -MOD(a, 2), x, Real)", "x = IF(MOD(a, 2) = 0, 0)"),
    ("SOLVE(x^2 = -FLOOR(a)^2, x, Real)", "x = IF(FLOOR(a) = 0, 0)"),
    ("SOLVE(x^2 = -MOD(a, 2)*b^2, x, Real)", "x = IF(MOD(a, 2) = 0 OR b = 0, 0)"),
    ("SOLVE(x = #i*SIN(a), x, Real)", "x = IF(SIN(a) = 0, 0)"),
    ("SOLVE(x^2 = -b^2, x, Real)", "x = IF(b = 0, 0)"),
    # `#e^(p + #i*q)` is real where `SIN(q) = 0`, and is `#e^p*COS(q)` there.
    ("SOLVE(x = #e^(#i*a), x, Real)", "x = IF(SIN(a) = 0, COS(a))"),
    ("SOLVE(x = #e^((1 + #i)*a), x, Real)", "x = IF(SIN(a) = 0, #e^a*COS(a))"),
    (
        "SOLVE(x^2 = #e^(#i*a) + 2, x, Real)",
        "x = IF(SIN(a) = 0, -SQRT(COS(a) + 2)) OR x = IF(SIN(a) = 0, SQRT(COS(a) + 2))",
    ),
    # COS of `w` is a function of `w^2` real on the reals, so it is real where `w^2` is,
    # and `COS(SQRT(a))` for every `a`; under a root it must not be negative too.
    ("SOLVE(x = COS(SQRT(a)), x, Real)", "x = COS(SQRT(a))"),
    (
        "SOLVE(x^2 = COS(SQRT(a)), x, Real)",
        "x = IF(COS(SQRT(a)) >= 0, -SQRT(COS(SQRT(a))))"
        " OR x = IF(COS(SQRT(a)) >= 0, SQRT(COS(SQRT(a))))",
    ),
    (
        "SOLVE(x = COSH(SQRT(a)) + SQRT(a), x, Real)",
        "x = IF(a >= 0, COSH(SQRT(a)) + SQRT(a))",
    ),
    # Where the structure doesn't decide it, the imaginary part is solved on each side
    # of where the radicand changes sign: `a^(1/3) + 1` has a positive real part for
    # every `a`, so `#i` times it is real for none, and `COS(SQRT(a) + 1)` has the
    # imaginary part `-SIN(1)*SINH(SQRT(-a))` at a negative `a`.
    ("SOLVE(x = #i*(a^(1/3) + 1), x, Real)", "false"),
    ("SOLVE(x = #i*(a^(1/5) + 1), x, Real)", "false"),
    ("SOLVE(x = #i*((a - 1)^(1/3) + 1), x, Real)", "false"),
    ("SOLVE(x = #i*(SQRT(a) + 1), x, Real)", "false"),
    ("SOLVE(x = COS(SQRT(a) + 1), x, Real)", "x = IF(a >= 0, COS(SQRT(a) + 1))"),
    # Where the exact condition isn't found, the solution stays as it is:
    # `SQRT(a) - SQRT(b)` is real where `a = b < 0` too.
    ("SOLVE(x = SQRT(a) - SQRT(b), x, Real)", "x = SQRT(a) - SQRT(b)"),
    (
        "SOLVE(x^2 = SQRT(a) + SQRT(b), x, Real)",
        "x = -SQRT(SQRT(a) + SQRT(b)) OR x = SQRT(SQRT(a) + SQRT(b))",
    ),
]


@pytest.mark.parametrize(("text", "expected"), REAL_WHERE, ids=str)
def test_a_real_solution_states_where_it_is_real(text, expected):
    assert simp(text) == expected


#: A condition that is an inequality in a function of the parameter that repeats holds on
#: ranges in every period, which sympy solves for one period only: `SIN(a) >= 0` would be
#: `0 <= a <= pi`, and leave out `a = 7`. Such a condition is stated as it is, with what
#: holds for every value or for none decided, and so is one in a repeating function
#: inside another, as `SIN(a) + a >= 0`, which isn't solved at all.
PERIODIC_CONDITIONS = [
    (
        "SOLVE(x^2 = SIN(a), x, Real)",
        "x = IF(SIN(a) >= 0, -SQRT(SIN(a))) OR x = IF(SIN(a) >= 0, SQRT(SIN(a)))",
    ),
    ("SOLVE(#e^x = SIN(a), x, Real)", "x = IF(SIN(a) > 0, LN(SIN(a)))"),
    (
        "SOLVE(x*#e^x = SIN(a), x, Real)",
        "x = IF(SIN(a) < 0 AND SIN(a) >= -#e^(-1), LAMBERTW(SIN(a), -1))"
        " OR x = IF(SIN(a) >= -#e^(-1), LAMBERTW(SIN(a)))",
    ),
    (
        "SOLVE(x^2 = TAN(a), x, Real)",
        "x = IF(TAN(a) >= 0, -SQRT(TAN(a))) OR x = IF(TAN(a) >= 0, SQRT(TAN(a)))",
    ),
    (
        "SOLVE(x^2 = SIN(a) - COS(a), x, Real)",
        "x = IF(SIN(a) - COS(a) >= 0, -SQRT(SIN(a) - COS(a)))"
        " OR x = IF(SIN(a) - COS(a) >= 0, SQRT(SIN(a) - COS(a)))",
    ),
    (
        "SOLVE(x^2 = SIN(a)^2 - 1/2, x, Real)",
        "x = IF(SIN(a)^2 >= 1/2, -SQRT(2)*SQRT(2*SIN(a)^2 - 1)/2)"
        " OR x = IF(SIN(a)^2 >= 1/2, SQRT(2)*SQRT(2*SIN(a)^2 - 1)/2)",
    ),
    (
        "SOLVE(x^2 = a + SIN(a), x, Real)",
        "x = IF(SIN(a) + a >= 0, -SQRT(SIN(a) + a))"
        " OR x = IF(SIN(a) + a >= 0, SQRT(SIN(a) + a))",
    ),
    ("SOLUTIONS(#e^x = SIN(a), x, Real)", "[IF(SIN(a) > 0, LN(SIN(a)))]"),
    # One that holds for every value or for none is decided as before.
    ("SOLVE(x^2 = SIN(a) + 2, x, Real)", "x = -SQRT(SIN(a) + 2) OR x = SQRT(SIN(a) + 2)"),
    ("SOLVE(x^2 = SIN(a) - 2, x, Real)", "false"),
    # The range of an inverse function and of a root, solving over the complexes.
    ("SOLVE(SQRT(x) = SIN(a), x)", "x = IF(SIN(a) >= 0, SIN(a)^2)"),
    (
        "SOLVE(ASIN(x) = 2*SIN(a), x)",
        "x = IF(SIN(a) >= -pi/4 AND SIN(a) <= pi/4, SIN(2*SIN(a)))",
    ),
    (
        "SOLVE(ATAN(x) = 2*SIN(a), x)",
        "x = IF(SIN(a) > -pi/4 AND SIN(a) < pi/4, TAN(2*SIN(a)))",
    ),
    ("SOLVE(ASIN(x) = SIN(a)/2, x)", "x = SIN(SIN(a)/2)"),
    # A range with one side decided by the angle's sign alone.
    ("SOLVE(ATAN(x) = SIN(a)^2, x)", "x = TAN(SIN(a)^2)"),
    ("SOLVE(ASIN(x) = 2*SIN(a)^2, x)", "x = IF(SIN(a)^2 <= pi/4, SIN(2*SIN(a)^2))"),
]


@pytest.mark.parametrize(("text", "expected"), PERIODIC_CONDITIONS, ids=str)
def test_a_periodic_condition_on_a_parameter_holds_in_every_period(text, expected):
    assert simp(text) == expected


#: Declared domains decide the condition where they can: a solution real at every value
#: of the domain has none, one real at none is dropped, and a parameter declared
#: complex leaves the solution as it is.
REAL_WHERE_DECLARED = [
    (
        "a :epsilon Real (0, inf)",
        "SOLVE(x^2 = a, x, Real)",
        "x = -SQRT(a) OR x = SQRT(a)",
    ),
    ("a :epsilon Real [0, inf)", "SOLVE(x^2 = a, x, Real)", "x = -SQRT(a) OR x = SQRT(a)"),
    ("a :epsilon Real (1, 5)", "SOLVE(x^2 = a, x, Real)", "x = -SQRT(a) OR x = SQRT(a)"),
    ("a :epsilon Real (-inf, 0)", "SOLVE(x^2 = a, x, Real)", "false"),
    ("a :epsilon Complex", "SOLVE(x^2 = a, x, Real)", "x = -SQRT(a) OR x = SQRT(a)"),
    (
        "a :epsilon Integer",
        "SOLVE(x^2 = a, x, Real)",
        "x = IF(a >= 0, -SQRT(a)) OR x = IF(a >= 0, SQRT(a))",
    ),
    (
        "a :epsilon Real (-1/2, 1/2)",
        "SOLVE(SIN(x) = a, x, Real)",
        "x = ASIN(a) + 2*pi*@n1 OR x = -ASIN(a) + 2*pi*@n1 + pi",
    ),
    (
        "a :epsilon Complex",
        "SOLVE(SIN(x) = a, x, Real)",
        "x = ASIN(a) + 2*pi*@n1 OR x = -ASIN(a) + 2*pi*@n1 + pi",
    ),
    ("a :epsilon Real (-inf, 0)", "SOLVE(#e^x = a, x, Real)", "false"),
    (
        "a :epsilon Real (0, inf)",
        "SOLVE(x^2 + a*x + 1 = 0, x, Real)",
        "x = IF(a >= 2, -SQRT(a + 2)*SQRT(a - 2)/2 - a/2)"
        " OR x = IF(a >= 2, SQRT(a + 2)*SQRT(a - 2)/2 - a/2)",
    ),
    # `#i*SQRT(a)` is real only where `a = 0`, where both solutions are 0.
    ("a :epsilon Real [0, inf)", "SOLVE(x^2 + a = 0, x, Real)", "x = IF(a = 0, 0)"),
]


@pytest.mark.parametrize(("declaration", "text", "expected"), REAL_WHERE_DECLARED, ids=str)
def test_a_declared_domain_decides_where_a_real_solution_is_real(
    declaration, text, expected
):
    name, domain = domain_of_node(parse(declaration))
    assert simp(text, Context(domains={name: domain})) == expected


def test_real_is_answered_in_every_precision_mode():
    for context in (APPROXIMATE, MIXED):
        assert simp("SOLVE(x^3 - x + 5 = 0, x, Real)", context) == "x = -1.904160859"


def test_real_does_not_make_a_declared_domain_filter():
    state = ParseState()
    name, domain = domain_of_node(parse("x :epsilon Real", state))
    context = Context(domains={name: domain})
    assert set(simplify(parse("SOLVE(x^2 + 1, x)"), context).text.split(" OR ")) == {
        "x = #i",
        "x = -#i",
    }
    positive = Context(domains=dict([domain_of_node(parse("x :epsilon Real (0, inf)"))]))
    assert set(simplify(parse("SOLVE(x^2 = 4, x)"), positive).text.split(" OR ")) == {
        "x = -2",
        "x = 2",
    }


def test_bounds_keep_the_real_solutions_between_them():
    assert simp("SOLVE(x^2 = 4, x, 0, 10)") == "x = 2"
    assert simp("SOLUTIONS(x^2 = 4, x, 0, 10)") == "[2]"
    assert simp("SOLVE(x^2 = 4, x, 3, 10)") == "false"
    assert simp("SOLVE((x - 1)^2 = 0, x, 0, 3)") == "x = 1"


def test_bounds_search_numerically_only_where_numbers_are_asked_for():
    """In Exact precision an equation without exact solutions stays unsolved; in
    Approximate precision it is searched between the bounds."""
    assert simp("SOLVE(x^5 - x + 1 = 0, x, -10, 10)") == "x^5 - x = -1"
    assert simp("SOLVE(x^5 - x + 1 = 0, x, -10, 10)", APPROXIMATE) == "x = -1.167303978"


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=lambda c: str(c.precision))
def test_bounds_search_for_a_root_in_them_not_near_the_origin(context):
    """The search without bounds finds the root nearest the origin; one in the bounds is
    found as `NSOLVE` finds it (Hawaii lab, `SIN(x) = x^2` between 0.5 and 1)."""
    assert simp("SOLVE(SIN(x) = x^2, x, 0.5, 1)", context) == "x = 0.8767262153"
    assert simp("SOLUTIONS(SIN(x) = x^2, x, 0.5, 1)", context) == "[0.8767262153]"
    assert simp("SOLVE(LN(x) - x^(1/4), x, 5000, 6000)", context) == "x = 5503.664689"
    assert simp("SOLVE(SIN(x) = x^2, x, 2, 3)", context) == "false"


#: Derive's help offers bounds only to numeric solving (6.1, Solve > Expression: "This
#: option is only available if the Numerically solution method is selected"); here
#: `SOLVE(u, x, a, b)` is the real solutions between a and b in every precision mode.
#: A periodic family is written whole only where no bounds are asked for: within bounds
#: it is every member in them, and a periodic inequality is solved in every period they
#: meet. Where the members can't be placed
#: exactly, or there are more than 1000 of them or more than 200 ranges, the relation
#: is left unsolved, and SOLUTIONS stays as written.
BOUNDED_FAMILIES = [
    ("SOLVE(SIN(x) = 0, x, 0, 10)", "x = 0 OR x = pi OR x = 2*pi OR x = 3*pi"),
    ("SOLUTIONS(SIN(x) = 0, x, 0, 10)", "[0, pi, 2*pi, 3*pi]"),
    ("SOLVE(SIN(x) = 0, x, -10, -1)", "x = -3*pi OR x = -2*pi OR x = -pi"),
    ("SOLVE(SIN(x) = 0, x, pi, 2*pi)", "x = pi OR x = 2*pi"),
    ("SOLVE(SIN(x) = 0, x, SQRT(2), 7)", "x = pi OR x = 2*pi"),
    ("SOLVE(SIN(x) = 0, x, 4, 6)", "false"),
    ("SOLVE(SIN(x) = 0, x, 10, 0)", "false"),
    ("SOLVE(COS(x) = 0, x, 0, 10)", "x = pi/2 OR x = 3*pi/2 OR x = 5*pi/2"),
    ("SOLVE(TAN(x) = 1, x, 0, 10)", "x = pi/4 OR x = 5*pi/4 OR x = 9*pi/4"),
    # Within bounds the solutions go along the real line, in SOLUTIONS as in SOLVE.
    (
        "SOLVE(TAN(x) = 1, x, -3, 10)",
        "x = -3*pi/4 OR x = pi/4 OR x = 5*pi/4 OR x = 9*pi/4",
    ),
    ("SOLUTIONS(TAN(x) = 1, x, -3, 10)", "[-3*pi/4, pi/4, 5*pi/4, 9*pi/4]"),
    (
        "SOLVE([TAN(x) = 1], x, -3, 10)",
        "[x = -3*pi/4, x = pi/4, x = 5*pi/4, x = 9*pi/4]",
    ),
    ("SOLVE(x^3 = x, x, -2, 2)", "x = -1 OR x = 0 OR x = 1"),
    ("SOLUTIONS(x^2 = 4, x, -10, 10)", "[-2, 2]"),
    # Solutions that the parameters put in the bounds or not can't be placed on the
    # line: they come after those that can.
    (
        "SOLVE(x^3 - a*x = 0, x, -10, 10)",
        "x = 0 OR x = -SQRT(a) AND -10 <= -SQRT(a) AND -SQRT(a) <= 10"
        " OR x = SQRT(a) AND -10 <= SQRT(a) AND SQRT(a) <= 10",
    ),
    (
        "SOLVE((x^2 - a)*SIN(x) = 0, x, -4, 4)",
        "x = -pi OR x = 0 OR x = pi"
        " OR x = -SQRT(a) AND -4 <= -SQRT(a) AND -SQRT(a) <= 4"
        " OR x = SQRT(a) AND -4 <= SQRT(a) AND SQRT(a) <= 4",
    ),
    # Solutions under conditions are ordered by their conditions, as without bounds.
    ("SOLVE(SIN(x) = 0 AND x = a, x, 0, 4)", "x = 0 AND a = 0 OR x = pi AND a = pi"),
    (
        "SOLVE(SIN(2*x) = 1/2, x, 0, 10)",
        "x = pi/12 OR x = 5*pi/12 OR x = 13*pi/12 OR x = 17*pi/12"
        " OR x = 25*pi/12 OR x = 29*pi/12 OR x = 37*pi/12",
    ),
    (
        "SOLVE(COS(x) = 1/2, x, -7, 7)",
        "x = -5*pi/3 OR x = -pi/3 OR x = pi/3 OR x = 5*pi/3",
    ),
    # Members whose offset is not a rational multiple of pi are placed as exactly.
    (
        "SOLVE(SIN(x) = 1/3, x, 0, 10)",
        "x = ASIN(1/3) OR x = pi - ASIN(1/3) OR x = 2*pi + ASIN(1/3)"
        " OR x = 3*pi - ASIN(1/3)",
    ),
    (
        "SOLUTIONS(SIN(x) = 1/3, x, 0, 10)",
        "[ASIN(1/3), pi - ASIN(1/3), 2*pi + ASIN(1/3), 3*pi - ASIN(1/3)]",
    ),
    (
        "SOLVE(COS(x) = 1/3, x, 0, 10)",
        "x = ACOS(1/3) OR x = 2*pi - ACOS(1/3) OR x = 2*pi + ACOS(1/3)",
    ),
    (
        "SOLVE(SIN(x) = 1/3, x, ASIN(1/3) + 1/10^30, 3*pi - ASIN(1/3))",
        "x = pi - ASIN(1/3) OR x = 2*pi + ASIN(1/3) OR x = 3*pi - ASIN(1/3)",
    ),
    (
        "SOLVE(SIN(x) > 1/3, x, 0, 10)",
        "ASIN(1/3) < x < pi - ASIN(1/3) OR 2*pi + ASIN(1/3) < x < 3*pi - ASIN(1/3)",
    ),
    (
        "SOLVE(COS(x) <= 1/3, x, 0, 10)",
        "ACOS(1/3) <= x <= 2*pi - ACOS(1/3) OR 2*pi + ACOS(1/3) <= x <= 10",
    ),
    ("SOLVE((x - 5)*SIN(x) = 0, x, 0, 7)", "x = 0 OR x = pi OR x = 5 OR x = 2*pi"),
    # The members where the equation is undefined are left out.
    ("SOLVE(SIN(x)/x = 0, x, -4, 4)", "x = -pi OR x = pi"),
    # A family with an imaginary step has one real member at most, and one with an
    # imaginary offset none.
    ("SOLVE(EXP(x) = 1, x, -1, 1)", "x = 0"),
    ("SOLVE(EXP(x) = -2, x, 0, 10)", "false"),
    ("SOLVE(SIN(x) = 2, x, 0, 10)", "false"),
    (
        "SOLVE(SIN(x) = 1/2 AND a = b, x, 0, 10)",
        "(x = pi/6 OR x = 5*pi/6 OR x = 13*pi/6 OR x = 17*pi/6) AND a = b",
    ),
    # 1000 members are listed, 1001 are too many.
    ("DIMENSION(SOLUTIONS(SIN(x) = 0, x, 0, 400))", "128"),
    ("DIMENSION(SOLUTIONS(SIN(x) = 0, x, 0, 3140))", "1000"),
    ("SOLVE(SIN(x) = 0, x, 0, 3142)", "SIN(x) = 0"),
    ("SOLUTIONS(SIN(x) = 0, x, 0, 3142)", "SOLUTIONS(SIN(x) = 0, x, 0, 3142)"),
    (
        "SOLUTIONS(SIN(x) = 0 OR x = 1, x, 0, 3142)",
        "SOLUTIONS(SIN(x) = 0 OR x = 1, x, 0, 3142)",
    ),
    ("SOLVE(SIN(x) = 0, x, 0, inf)", "SIN(x) = 0"),
    ("SOLVE(SIN(x) = a, x, 0, 10)", "SIN(x) - a = 0"),
    ("SOLUTIONS(SIN(x) = a, x, 0, 10)", "[]"),
    # Infinite bounds bound nothing, so the family is written as without them, but
    # for the real solutions only.
    ("SOLVE(SIN(x) = 0, x, -inf, inf)", "x = pi*@n1"),
    ("SOLVE(#e^x = 2, x, -inf, inf)", "x = LN(2)"),
    ("SOLVE(SIN(x) = 2, x, -inf, inf)", "false"),
    ("SOLVE(SIN(x) > 0, x, 0, 10)", "0 < x < pi OR 2*pi < x < 3*pi"),
    ("SOLVE(SIN(x) >= 0, x, -1, 7)", "0 <= x <= pi OR 2*pi <= x <= 7"),
    ("SOLVE(COS(x) >= 0, x, 0, 10)", "0 <= x <= pi/2 OR 3*pi/2 <= x <= 5*pi/2"),
    (
        "SOLVE(SIN(x) /= 0, x, 0, 10)",
        "0 < x < pi OR pi < x < 2*pi OR 2*pi < x < 3*pi OR 3*pi < x <= 10",
    ),
    ("SOLVE(SIN(x) > 0, x, 0, inf)", "SIN(x) > 0"),
    # Ranges in up to 200 periods are listed, those in 201 are too many, and so are
    # 201 excluded values.
    ("DIMENSION(SOLVE([SIN(x) > 0], x, 0, 1256))", "200"),
    ("SOLVE(SIN(x) > 0, x, 0, 1257)", "SIN(x) > 0"),
    ("SOLVE(COS(x) >= 0, x, 0, 2000)", "COS(x) >= 0"),
    ("DIMENSION(SOLVE([SIN(x) /= 0], x, 0, 628))", "200"),
    ("SOLVE(SIN(x) /= 0, x, 0, 629)", "SIN(x) /= 0"),
    ("SOLUTIONS(SIN(x) /= 0, x, 0, 629)", "SOLUTIONS(SIN(x) /= 0, x, 0, 629)"),
    # Values count against the most values listed, not the most ranges.
    ("DIMENSION(SOLVE([(COS(x) - 1/2)^2*SIN(x)^2 <= 0], x, 0, 600))", "382"),
    ("SOLVE(SIN(x)^2 <= 0, x, 0, 3142)", "SIN(x)^2 <= 0"),
    # The most ranges, with the values at their ends taken in.
    ("DIMENSION(SOLVE([SIN(x) <= 0], x, 0, 1250))", "200"),
    # Only the values in the bounds count, and are excluded.
    ("SOLVE(PRODUCT(x - k, k, 1, 101) /= 0, x, 0, 2)", "0 <= x < 1 OR 1 < x < 2"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED_FAMILIES, ids=str)
def test_bounds_hold_every_member_of_a_family_of_solutions_in_them(text, expected):
    assert simp(text) == expected


#: Relations that must all hold, one of them periodic, are solved each on its own in the
#: bounds, and the solutions are those common to all: the values of an equation at which
#: the other relations are proved to hold, or the ranges of the inequalities
#: intersected. Solved as a system, they would give the solutions near the origin only.
BOUNDED_CONJUNCTIONS = [
    (
        "SOLVE(SIN(x) = 0 AND COS(x) = 1, x, 0, 20)",
        "x = 0 OR x = 2*pi OR x = 4*pi OR x = 6*pi",
    ),
    ("SOLUTIONS(SIN(x) = 0 AND COS(x) = 1, x, 0, 20)", "[0, 2*pi, 4*pi, 6*pi]"),
    (
        "SOLVE([SIN(x) = 0, COS(x) = 1], x, 0, 20)",
        "[x = 0, x = 2*pi, x = 4*pi, x = 6*pi]",
    ),
    ("SOLVE(SIN(x) = 0 AND x > 1, x, 0, 10)", "x = pi OR x = 2*pi OR x = 3*pi"),
    ("SOLUTIONS(SIN(x) = 0 AND x > 1, x, 0, 10)", "[pi, 2*pi, 3*pi]"),
    (
        "SOLVE(SIN(x) = 0 AND COS(x) = 1 AND x > 1, x, 0, 20)",
        "x = 2*pi OR x = 4*pi OR x = 6*pi",
    ),
    (
        "SOLVE(SIN(x) = 1/2 AND COS(x) > 0, x, 0, 14)",
        "x = pi/6 OR x = 13*pi/6 OR x = 25*pi/6",
    ),
    (
        "SOLVE(SIN(x) = SQRT(2)/2 AND COS(x) = SQRT(2)/2, x, -10, 10)",
        "x = -7*pi/4 OR x = pi/4 OR x = 9*pi/4",
    ),
    ("SOLVE(SIN(x) = 0 AND x /= pi, x, 0, 10)", "x = 0 OR x = 2*pi OR x = 3*pi"),
    (
        "SOLVE((SIN(x) = 0 OR COS(x) = 0) AND x > 2, x, 0, 7)",
        "x = pi OR x = 3*pi/2 OR x = 2*pi",
    ),
    # TAN is undefined at the zeros of COS.
    ("SOLVE(COS(x) = 0 AND TAN(x) > 0, x, 0, 10)", "false"),
    # A relation in a parameter at a value is the condition the value holds under.
    ("SOLVE(SIN(x) = 0 AND x > a, x, 0, 4)", "x = 0 AND a < 0 OR x = pi AND a < pi"),
    ("SOLUTIONS(SIN(x) = 0 AND x > a, x, 0, 4)", "[IF(a < 0, 0), IF(a < pi, pi)]"),
    ("SOLVE(SIN(x) = 0 AND x = a, x, 0, 4)", "x = 0 AND a = 0 OR x = pi AND a = pi"),
    (
        "SOLVE(SIN(x) = 0 AND a = b AND x > 1, x, 0, 10)",
        "(x = pi OR x = 2*pi OR x = 3*pi) AND a = b",
    ),
    (
        "SOLVE(SIN(x) >= 0 AND COS(x) <= 0, x, -7, 7)",
        "-3*pi/2 <= x <= -pi OR pi/2 <= x <= pi",
    ),
    ("SOLVE(SIN(x) > 0 AND COS(x) > 0, x, 0, 10)", "0 < x < pi/2 OR 2*pi < x < 5*pi/2"),
    # Members that can't be placed or are too many leave the relations unsolved, as
    # does an equation without an exact solution.
    ("SOLVE(SIN(x) = 0 AND COS(x) = 1, x, 0, 7000)", "SIN(x) = 0 AND COS(x) = 1"),
    (
        "SOLUTIONS(SIN(x) = 0 AND COS(x) = 1, x, 0, 7000)",
        "SOLUTIONS(SIN(x) = 0 AND COS(x) = 1, x, 0, 7000)",
    ),
    # Ranges too many to list don't matter where the values of an equation are checked.
    ("DIMENSION(SOLUTIONS(SIN(x) = 0 AND COS(x) > 0, x, 0, 2000))", "319"),
    ("SOLVE(SIN(x) = 0 AND COS(x) = 1, x, 0, inf)", "SIN(x) = 0 AND COS(x) = 1"),
    ("SOLVE(SIN(x) = a AND x > 1, x, 0, 10)", "SIN(x) - a = 0 AND x - 1 > 0"),
    ("SOLVE(x^5 - x + 1 = 0 AND SIN(x) < 0, x, -2, 2)", "x^5 - x = -1 AND SIN(x) < 0"),
    # Without bounds a periodic conjunction with an inequality has no sample to stand
    # for its solutions.
    ("SOLVE(SIN(x) = 0 AND x > 1, x)", "SIN(x) = 0 AND x - 1 > 0"),
    ("SOLVE(SIN(x) > 0 AND x < 5, x)", "SIN(x) > 0 AND x - 5 < 0"),
]


@pytest.mark.parametrize(("text", "expected"), BOUNDED_CONJUNCTIONS, ids=str)
def test_bounds_hold_every_solution_of_a_periodic_conjunction_in_them(text, expected):
    assert simp(text) == expected


#: A periodic conjunction without bounds given is bounded by its own inequalities linear
#: in the variable, which also decide whether an end is a solution:
#: `SOLVE(SIN(x) = 1/2 AND -3 < x <= 10, x)` is what `SOLVE(SIN(x) = 1/2, x, -3, 10)`
#: is.
CONJUNCTIONS_BOUNDED_BY_INEQUALITIES = [
    (
        "SOLVE(SIN(x) = 1/2 AND -3 < x <= 10, x)",
        "x = pi/6 OR x = 5*pi/6 OR x = 13*pi/6 OR x = 17*pi/6",
    ),
    ("SOLUTIONS(SIN(x) = 1/2 AND -3 < x <= 10, x)", "[pi/6, 5*pi/6, 13*pi/6, 17*pi/6]"),
    ("SOLVE(SIN(x) = 0 AND 0 < x <= 2*pi, x)", "x = pi OR x = 2*pi"),
    ("SOLVE(SIN(x) = 0 AND 0 <= x < 2*pi, x)", "x = 0 OR x = pi"),
    ("SOLVE(SIN(x) = 0 AND 3 - x > 0 AND x >= -4, x)", "x = -pi OR x = 0"),
    # The nearest end on each side bounds.
    (
        "SOLVE(SIN(x) = 0 AND 1 < x AND x > SQRT(2) AND 2*x < 20 AND x < 7, x)",
        "x = pi OR x = 2*pi",
    ),
    ("SOLVE(SIN(x) = 0 AND x > 5 AND x < 1, x)", "false"),
    # The solutions go along the real line, as within bounds given.
    (
        "SOLVE(TAN(x) = 1 AND -3 < x < 10, x)",
        "x = -3*pi/4 OR x = pi/4 OR x = 5*pi/4 OR x = 9*pi/4",
    ),
    ("SOLUTIONS(TAN(x) = 1 AND -3 < x < 10, x)", "[-3*pi/4, pi/4, 5*pi/4, 9*pi/4]"),
    ("SOLVE(SIN(x) >= 0 AND 0 < x < 2*pi, x)", "0 < x <= pi"),
    ("SOLVE(SIN(x) > 0 AND 0 <= x <= 10, x)", "0 < x < pi OR 2*pi < x < 3*pi"),
    (
        "SOLVE(SIN(x) = 1/3 AND 0 <= x <= 10, x)",
        "x = ASIN(1/3) OR x = pi - ASIN(1/3) OR x = 2*pi + ASIN(1/3)"
        " OR x = 3*pi - ASIN(1/3)",
    ),
    (
        "SOLVE(SIN(x) = 1/2 AND -3 < x <= 10 AND a = b, x)",
        "(x = pi/6 OR x = 5*pi/6 OR x = 13*pi/6 OR x = 17*pi/6) AND a = b",
    ),
    ("SOLVE(SIN(x) = 0 AND x > a AND 0 < x < 4, x)", "x = pi AND a < pi"),
    # Bounds given are the ones solved in.
    ("SOLVE(SIN(x) = 0 AND 0 < x < 10, x, 4, 20)", "x = 2*pi OR x = 3*pi"),
    # An end in a parameter, or on one side only, bounds nothing, and too many solutions
    # aren't listed.
    ("SOLVE(SIN(x) = 0 AND 0 < x < a, x)", "SIN(x) = 0 AND -x < 0 AND x - a < 0"),
    ("SOLVE(SIN(x) = 0 AND x > 1, x)", "SIN(x) = 0 AND x - 1 > 0"),
    ("SOLVE(SIN(x) = 0 AND 0 < x < 4000, x)", "SIN(x) = 0 AND -x < 0 AND x - 4000 < 0"),
    (
        "SOLUTIONS(SIN(x) = 0 AND 0 < x < 4000, x)",
        "SOLUTIONS(SIN(x) = 0 AND 0 < x < 4000, x)",
    ),
]


@pytest.mark.parametrize(
    ("text", "expected"), CONJUNCTIONS_BOUNDED_BY_INEQUALITIES, ids=str
)
def test_inequalities_bound_a_periodic_conjunction(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=lambda c: str(c.precision))
def test_inequalities_bound_a_conjunction_in_every_precision_mode(context):
    assert simp("SOLVE(SIN(x) = 1/2 AND -3 < x <= 10, x)", context) == (
        "x = 0.5235987755 OR x = 2.617993877 OR x = 6.806784082 OR x = 8.901179185"
    )
    assert sol("SIN(x) = 1/2 AND -3 < x <= 10", context=context) == [
        "x = 0.5235987755",
        "x = 2.617993877",
        "x = 6.806784082",
        "x = 8.901179185",
    ]


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=lambda c: str(c.precision))
def test_bounds_list_every_solution_of_a_conjunction_in_every_precision_mode(context):
    assert simp("SOLVE(SIN(x) = 0 AND x > 1, x, 0, 10)", context) == (
        "x = 3.141592653 OR x = 6.283185307 OR x = 9.424777960"
    )
    assert simp("SOLUTIONS(SIN(x) = 0 AND COS(x) = 1, x, 0, 20)", context) == (
        "[0, 6.283185307, 12.56637061, 18.84955592]"
    )
    # An equation solved only by a numeric search has more roots than one search finds.
    assert simp("SOLVE(SIN(x) = x/5 AND COS(x) > 0, x, -10, 10)", context) == (
        "5*SIN(x) - x = 0 AND COS(x) > 0"
    )


#: Rederive's help gives bounds to one variable, `SOLVE(u, x, a, b)`; with several, a
#: call stays as written rather than answer as if there were none: the solutions near
#: the origin of a periodic system would read as all of those in the bounds.
@pytest.mark.parametrize(
    "text",
    [
        "SOLVE([SIN(x) = 0, y = 1], [x, y], 0, 10)",
        "SOLUTIONS([SIN(x) = 0, y = 1], [x, y], 0, 10)",
        "SOLVE([x + y = 3, x - y = 1], [x, y], 5, 10)",
    ],
    ids=str,
)
def test_bounds_on_several_variables_leave_the_call_as_written(text):
    assert simp(text) == text


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=lambda c: str(c.precision))
def test_bounds_list_the_members_of_a_family_in_every_precision_mode(context):
    assert simp("SOLVE(SIN(x) = 0, x, 0, 10)", context) == (
        "x = 0 OR x = 3.141592653 OR x = 6.283185307 OR x = 9.424777960"
    )
    assert simp("SOLVE(SIN(x)/x = 0, x, -4, 4)", context) == (
        "x = -3.141592653 OR x = 3.141592653"
    )
    assert simp("DIMENSION(SOLUTIONS(SIN(x) = 0, x, 0, 400))", context) == "128"
    assert simp("SOLVE(SIN(x) = 1/3, x, 0, 10)", context) == (
        "x = 0.3398369094 OR x = 2.801755744 OR x = 6.623022216 OR x = 9.084941051"
    )
    assert simp("SOLVE(SIN(x) > 1/3, x, 0, 10)", context) == (
        "0.3398369094 < x < 2.801755744 OR 6.623022216 < x < 9.084941051"
    )
    # Too many members to list are no reason to search for one of them.
    assert simp("SOLVE(SIN(x) = 0, x, 0, 4000)", context) == "SIN(x) = 0"
    assert simp("SOLUTIONS(SIN(x) = 0, x, 0, 4000)", context) == (
        "SOLUTIONS(SIN(x) = 0, x, 0, 4000)"
    )


@pytest.mark.parametrize("context", [EXACT, APPROXIMATE], ids=["Exact", "Approximate"])
def test_solve_command_bounds_a_periodic_inequality_in_every_period(context):
    pi = "pi" if context is EXACT else "3.141592653"
    two_pi, three_pi = (
        ("2*pi", "3*pi") if context is EXACT else ("6.283185307", "9.424777960")
    )
    assert sol("SIN(x) > 0", context=context, bounds=("0", "10")) == [
        f"0 < x < {pi}",
        f"{two_pi} < x < {three_pi}",
    ]


# -- linear systems -------------------------------------------------------------


LINEAR = [
    ("SOLVE(5*x + 4*y = 60 AND x + 2*y = 18, [x, y])", "x = 8 AND y = 5"),
    ("SOLVE(4*x + y = 8 AND 8*x + 13*y = 48, [x, y])", "x = 14/11 AND y = 32/11"),
    ("SOLVE(0.3*x + 0.25*y = 10 AND 0.4*x + 0.5*y = 16, [x, y])", "x = 20 AND y = 16"),
    # An equation between vectors in a conjunction is the equations of its elements.
    ("SOLVE([x, y] = [1, 2] AND z = 3, [x, y, z])", "x = 1 AND y = 2 AND z = 3"),
    ("SOLVE([[x, y] = [1, 2], z = 3], [x, y, z])", "[x = 1 AND y = 2 AND z = 3]"),
    (
        "SOLVE(a*x + b*y + (a + b) = 0 AND c*x + d*y + (c + d) = 0, [x, y])",
        "x = -1 AND y = -1",
    ),
    (
        "SOLVE(p*x + q*y - (a*p + b*q) = 0 AND r*x + s*y - (a*r + b*s) = 0, [x, y])",
        "x = a AND y = b",
    ),
    (
        "SOLVE(x + 16*y + 3*z = 6 AND 9*x - 9*y + 2*z = 4 AND 21*x + 12*y - 35*z = -2,"
        " [x, y, z])",
        "x = 2006/3447 AND y = 850/3447 AND z = 188/383",
    ),
    ("SOLVE([-3*x + 2*y = 10, 2*x - 3*y = 5], [x, y])", "[x = -8 AND y = -7]"),
    (
        "SOLVE([12*a - 3*b - c - 19*d = 2, -3*a - 19*c = 0, -19*a + 3*c = 1,"
        " -a - 19*b - 3*(4*c - d) = 0], [a, b, c, d])",
        "[a = -19/370 AND b = -809/34225 AND c = 3/370 AND d = -9199/68450]",
    ),
    # Underdetermined: the reduced system, pivots as far left as they go.
    ("SOLVE(2*x + 6*y = 2 AND 3*x = 3 - 9*y, [x, y])", "x + 3*y = 1"),
    ("SOLVE(x + 3*y = 1 AND 2*x + 6*y = 3, [x, y])", "false"),
    (
        "SOLVE([x - y + 3*z = 10, 2*x + 4*y + 3*z = 2], [x, y, z])",
        "[x + 5*z/2 = 7 AND y - z/2 = -3]",
    ),
    (
        "SOLVE([x - y + 3*z = 10, 2*x + 4*y + 3*z = 2], [x, y])",
        "[x = 7 - 5*z/2 AND y = z/2 - 3]",
    ),
    (
        "SOLVE([2*x + 6*y - 3*z = -6, 4*x + 3*y + 3*z = 6, 4*x - 3*y + 9*z = k],"
        " [x, y, z])",
        "[x + 3*z/2 = 3 AND y - z = -2 AND k = 18]",
    ),
    ("SOLVE([q - p, p - q], [p, q])", "[p - q = 0]"),
    # Variables that share one free value are a line or plane, not every point.
    ("SOLVE([x = y, z = y], [x, y, z])", "[x - z = 0 AND y - z = 0]"),
    ("SOLVE([x - y = 0, x - z = 0], [x, y, z])", "[x - z = 0 AND y - z = 0]"),
    (
        "SOLVE([x - w = 0, y - w = 0, z - w = 0], [x, y, z, w])",
        "[x - w = 0 AND y - w = 0 AND z - w = 0]",
    ),
    ("SOLVE([x = y, z = y, a = b], [x, y, z])", "[x - z = 0 AND y - z = 0 AND a = b]"),
    ("SOLUTIONS([x = y, z = y], [x, y, z])", "[[@1, @1, @1]]"),
    # Inconsistent for most values of the parameters: the system holds where they meet
    # the condition, and in an identity the elimination doesn't know, everywhere.
    ("SOLVE([x + y = 1, 2*x + 2*y = k], [x, y])", "[x + y = 1 AND k = 2]"),
    ("SOLVE([x = a, x = b], x)", "[x = a AND a - b = 0]"),
    ("SOLVE(a = COS(t)^2 + 1 AND a = 2 - SIN(t)^2, a)", "a = 2 - SIN(t)^2"),
    ("SOLUTIONS(a = COS(t)^2 + 1 AND a = 2 - SIN(t)^2, a)", "[2 - SIN(t)^2]"),
    ("SOLVE([a = COS(t)^2, a = 2 - SIN(t)^2], a)", "[]"),
    # No equation in the variables: the conditions alone, unless they contradict.
    ("SOLVE([u = a, u = b], [p, q])", "[u = a AND u = b]"),
    ("SOLVE([u = 1, u = 2], [p, q])", "[]"),
    ("SOLVE([x = k, x = 1 + k, k = m], x)", "[]"),
    (
        "SOLVE([6*a/(5*COS(t)^2 + 4)^(3/2) + 1, 6*a/(9 - 5*SIN(t)^2)^(3/2) + 1] = [0, 0],"
        " a)",
        "a = SQRT(9 - 5*SIN(t)^2)*(5*SIN(t)^2 - 9)/6",
    ),
]


@pytest.mark.parametrize(("text", "expected"), LINEAR, ids=str)
def test_a_linear_system_is_solved_or_reduced(text, expected):
    assert simp(text) == expected


TWISTER = (
    "[2*a + l = 9, a + 2*f + e = 18, 2*e + l + f + n + t + a = 40, 2*e + n + t = 29,"
    " r + a + b + e = 22, r + a + 2*t + e = 31, 2*t + 2*a + r + n + l + e = 45,"
    " z + e + b + r + a = 23]"
)


def test_an_underdetermined_system_reduces_to_the_rows_of_its_echelon_form():
    """Eight equations in nine unknowns: `z` is determined, `t` stays free."""
    assert simp(f"SOLVE({TWISTER}, [a, b, e, f, l, n, r, t, z])") == (
        "[a - t/5 = 4/5 AND b - 2*t = -9 AND e + 3*t/5 = 58/5 AND f - t/5 = 14/5"
        " AND l + 2*t/5 = 37/5 AND n - t/5 = 29/5 AND r + 8*t/5 = 93/5 AND z = 1]"
    )
    assert simp(f"SOLVE({TWISTER}, [a, b, e, f, l, n, r, z])") == (
        "[a = t/5 + 4/5 AND b = 2*t - 9 AND e = 58/5 - 3*t/5 AND f = t/5 + 14/5"
        " AND l = 37/5 - 2*t/5 AND n = t/5 + 29/5 AND r = 93/5 - 8*t/5 AND z = 1]"
    )
    # `z` is not solved for, and the system holds for no `z` but 1.
    assert simp(f"SOLVE({TWISTER}, [a, b, e, f, l, n, r, t])") == (
        "[a - t/5 = 4/5 AND b - 2*t = -9 AND e + 3*t/5 = 58/5 AND f - t/5 = 14/5"
        " AND l + 2*t/5 = 37/5 AND n - t/5 = 29/5 AND r + 8*t/5 = 93/5 AND z = 1]"
    )
    assert simp(f"SOLUTIONS({TWISTER}, [a, b, e, f, l, n, r, t, z])") == (
        "[[@1, 10*@1 - 17, 14 - 3*@1, @1 + 2, 9 - 2*@1, @1 + 5, 25 - 8*@1, 5*@1 - 4, 1]]"
    )


def test_an_echelon_form_divides_only_by_a_pivot_nonzero_for_every_parameter():
    # Reducing would divide by `k - 2`, leaving rows undefined at `k = 2`, where the
    # solution `y = 1` holds for every `x`. The solution is written as found instead.
    assert simp("SOLVE([(k - 2)*x + y = 1, 2*(k - 2)*x + 2*y = 2], [x, y])") == (
        "[y = x*(2 - k) + 1]"
    )
    assert simp("SOLVE([(k - 2)*x + y + z = 1, x - y = 0], [x, y, z])") == (
        "[y = x AND z = x*(1 - k) + 1]"
    )


def test_variables_sharing_a_free_value_are_written_equal():
    # The free value of `x` is that of `y` too, which naming it `x` must not drop.
    assert simp("SOLVE([x*y = y^2, z = x^2, y = x], [x, y, z])") == "[y = x AND z = x^2]"


# -- nonlinear systems ----------------------------------------------------------


NONLINEAR = [
    (
        "SOLVE(x^2 + y^2 = 65 AND x - 5*y = -13, [x, y])",
        {"x = -8 AND y = 1", "x = 7 AND y = 4"},
    ),
    (
        "SOLVE(a + b = -7/2 AND a*b = 11/2, [a, b])",
        {
            "a = -7/4 - SQRT(39)*#i/4 AND b = -7/4 + SQRT(39)*#i/4",
            "a = -7/4 + SQRT(39)*#i/4 AND b = -7/4 - SQRT(39)*#i/4",
        },
    ),
    ("SOLVE(x^2 + y^2 = 1 AND x^2 + y^2 = 2, [x, y])", {"false"}),
    # Inconsistent only where `a` and `b` differ, so not `false`.
    (
        "SOLVE(x^2 + y^2 = a AND x^2 + y^2 = b, [x, y])",
        {"x^2 + y^2 - a = 0 AND x^2 + y^2 - b = 0"},
    ),
    (
        "SOLVE((3*u^2 - 1)/(10*u^2) = 0 AND -(3*u^4 - 4*u^2 + 1)/(10*u^2) = 0, u)",
        {"u = -SQRT(3)/3", "u = SQRT(3)/3"},
    ),
]


@pytest.mark.parametrize(("text", "expected"), NONLINEAR, ids=named)
def test_a_nonlinear_system_answers_with_its_solutions(text, expected):
    assert disjuncts(text) == expected


def test_a_vector_of_nonlinear_equations_answers_with_a_vector():
    assert elements("SOLVE([x^2 + y^2 = 65, x - 5*y = -13], [x, y])") == {
        "x = 7 AND y = 4",
        "x = -8 AND y = 1",
    }
    assert simp("SOLVE([x^2 + y^2 = 1, x^2 + y^2 = 2], [x, y])") == "[]"
    assert elements(
        "SOLVE([x^2 - x*y - y - 113, y^2 - x*y + x = -41], [x, y])"
    ) == {"x = 15 AND y = 7", "x = -61/5 AND y = -16/5"}


def test_logarithms_of_rationals_in_an_answer_are_one_logarithm():
    """As Simplify writes them, and as Derive 6.10 answers `SOLVE(LN(243/64)/3 =
    -3*LN(2) - c, c)` (DUG lin_frac.dfw). A system's answer is then that of its
    equation alone (Calculus Concepts Using Derive, Lab 4.5 #7)."""
    assert simp("SOLVE(LN(243/64)/3 = -3*LN(2) - c, c)") == "c = -LN(1944)/3"
    assert simp("SOLVE(53*#e^(10*r) = 72, r)") == "r = LN(72/53)/10 + #i*pi*@n1/5"
    assert simp("SOLVE([a = 53, a*#e^(10*r) = 72], [a, r])") == (
        "[a = 53 AND r = LN(72/53)/10 + #i*pi*@n1/5]"
    )
    assert simp("SOLVE([a = 64, a*#e^(3*c) = 243], [a, c], Real)") == (
        "[a = 64 AND c = LN(243/64)/3]"
    )


def test_a_system_in_an_angle_has_the_families_of_its_solutions():
    """A solution of a system in the sines and cosines of a variable fixes the angle up
    to a full turn, so each is a family with a step of a turn, and two whose other
    values are the same may make one of a half turn. Derive 6.10 lists three members of
    the families of `SOLVE([y = SIN(x), y = COS(x)], [x, y])`."""
    assert elements("SOLVE([a*COS(b) = 1, a*SIN(b) = 1], [a, b])") == {
        "a = SQRT(2) AND b = 2*pi*@n1 + pi/4",
        "a = -SQRT(2) AND b = 2*pi*@n1 - 3*pi/4",
    }
    assert simp("SOLVE([y = SIN(x), y = COS(x)], [x, y])") == (
        "[x = 2*pi*@n1 - 3*pi/4 AND y = -SQRT(2)/2,"
        " x = 2*pi*@n1 + pi/4 AND y = SQRT(2)/2]"
    )
    assert sol("[2 - s = SIN(t), s - 1 = -COS(t)]", ("s", "t")) == [
        "s = 2 AND t = 2*pi*@n1 + pi",
        "s = 1 AND t = 2*pi*@n1 + pi/2",
    ]
    # Where two particles collide (Calculus Concepts Using Derive, 8.5 #12): at (0, 3)
    # for s = t = 2 as well. The angle is `pi*t/2`.
    text = "[16/3 - 8*s/3 = 2*SIN(pi*t/2), 4*s - 5 = -3*COS(pi*t/2)]"
    assert sol(text, ("s", "t")) == [
        "s = 2 AND t = 4*@n1 + 2",
        "s = 5/4 AND t = 4*@n1 + 1",
    ]
    # A multiple of the angle is written in its sine and cosine. The solutions at
    # `pi/2` and `-pi/2` have the same `y`, and make one family.
    assert elements("SOLVE([y = SIN(2*x), y = COS(x)], [x, y])") == {
        "x = pi*@n1 + pi/2 AND y = 0",
        "x = 2*pi*@n1 + pi/6 AND y = SQRT(3)/2",
        "x = 2*pi*@n1 + 5*pi/6 AND y = -SQRT(3)/2",
    }
    # A tangent repeats every half turn, so two solutions half a turn apart are one
    # family, as `TAN(b) = 1/2` has one.
    assert simp("SOLVE([a*TAN(b) = 1, a = 2], [a, b])") == (
        "[a = 2 AND b = pi*@n1 + ATAN(1/2)]"
    )
    # A non-real sine has the non-real angles `SIN(x) = 2` has, each in the solution
    # with its cosine.
    assert simp("SOLVE([y = SIN(x), y = 2], [x, y])") == (
        "[x = 2*pi*@n1 + pi/2 + #i*LN(SQRT(3) + 2) AND y = 2,"
        " x = 2*pi*@n1 + pi/2 - #i*LN(SQRT(3) + 2) AND y = 2]"
    )
    assert simp("SOLVE([z = COS(x), SIN(x) = 2], [x, z])") == (
        "[x = 2*pi*@n1 + pi/2 + #i*LN(SQRT(3) + 2) AND z = -SQRT(3)*#i,"
        " x = 2*pi*@n1 + pi/2 - #i*LN(SQRT(3) + 2) AND z = SQRT(3)*#i]"
    )
    assert simp("SOLVE([z = SIN(x), COS(x) = 2], [x, z])") == (
        "[x = 2*pi*@n1 + #i*LN(SQRT(3) + 2) AND z = SQRT(3)*#i,"
        " x = 2*pi*@n1 - #i*LN(SQRT(3) + 2) AND z = -SQRT(3)*#i]"
    )


def test_a_system_in_an_angle_may_have_parameters():
    """Derive 6.10 (DUG LagrangeMulti_3.dfw) gives these two, with `u` a turn below
    the second as well, members of the same families. The cosine of `u` is positive in
    the first, which places it."""
    text = (
        "SOLVE([3*t = COS(u)*COS(v), 3*s = COS(u)*SIN(v), -t - 2*s = SIN(u)], [s, t, u])"
    )
    radicand = "-3*COS(2*v) + 4*SIN(2*v) + 23"
    assert elements(text) == {
        f"s = SQRT(2)*SIN(v)/SQRT({radicand}) AND t = SQRT(2)*COS(v)/SQRT({radicand})"
        " AND u = 2*pi*@n1 - ATAN(COS(v)/3 + 2*SIN(v)/3)",
        f"s = -SQRT(2)*SIN(v)/SQRT({radicand}) AND t = -SQRT(2)*COS(v)/SQRT({radicand})"
        " AND u = -ATAN(COS(v)/3 + 2*SIN(v)/3) + 2*pi*@n1 + pi",
    }


# -- SOLUTIONS ------------------------------------------------------------------


SOLUTIONS = [
    ("SOLUTIONS(x^2 - 1 = 0, x)", {"1", "-1"}),
    ("SOLUTIONS(2*x - 2*t - 5 = 0, x)", {"t + 5/2"}),
    ("SOLUTIONS((4 + k*3)*2^(1/2)*1/8 = 1, k)", {"4*SQRT(2)/3 - 4/3"}),
    ("SOLUTIONS(m*lambda^2 + b*lambda + k = 0, lambda)", {
        "-(SQRT(b^2 - 4*k*m) + b)/(2*m)", "(SQRT(b^2 - 4*k*m) - b)/(2*m)"
    }),
    ("SOLUTIONS(s^2 + 0.1*s + 9 = 0, s)", {
        "-1/20 + SQRT(3599)*#i/20", "-1/20 - SQRT(3599)*#i/20"
    }),
    ("SOLUTIONS(DIF((3*u^2 + 1)/(10*u), u), u)", {"SQRT(3)/3", "-SQRT(3)/3"}),
    ("SOLUTIONS(SQRT(3)/5 = (3*u^2 + 1)/(10*u), u)", {"SQRT(3)/3"}),
    ("SOLUTIONS(r^4 - 2*r^3 + 2*r^2 - 2*r + 1, r)", {"1", "#i", "-#i"}),
    ("SOLUTIONS(r^3 + 3*r^2 - 4*r - 12, r)", {"2", "-2", "-3"}),
    ("SOLUTIONS(x^4 - 1, x)", {"1", "-1", "#i", "-#i"}),
    ("SOLUTIONS(28*x^3 - 64*x^2 + 3*x + 45, x)", {"3/2", "-5/7"}),
    ("SOLUTIONS(SQRT(y) = x, y)", {"IF(x >= 0, x^2)"}),
    ("SOLUTIONS(x^2 + y^2 = 2*a^2 AND x - y = 0, [x, y])", {"[a, a]", "[-a, -a]"}),
    ("SOLUTIONS(a + b = 1 AND a*b = -2, [a, b])", {"[-1, 2]", "[2, -1]"}),
    (
        "SOLUTIONS([x + a*y + a^2*z = a^3, x + b*y + b^2*z = b^3,"
        " x + c*y + c^2*z = c^3], [x, y, z])",
        {"[a*b*c, -a*(b + c) - b*c, a + b + c]"},
    ),
    (
        "SOLUTIONS([0 = 10000*x^3 - 7500*x^2*y - 2200*x + 1800*y,"
        " 0 = -2500*x^3 + 1800*x - 1350*y], [x, y])",
        {"[0, 0]", "[SQRT(3)/5, 2*SQRT(3)/9]", "[-SQRT(3)/5, -2*SQRT(3)/9]"},
    ),
]


@pytest.mark.parametrize(("text", "expected"), SOLUTIONS, ids=named)
def test_solutions_lists_the_values(text, expected):
    assert elements(text) == expected


def test_solutions_without_solutions_or_with_every_value():
    assert simp("SOLUTIONS(x = x + 1, x)") == "[]"
    assert simp("SOLUTIONS(0 = 0, x)") == "[@1]"
    assert simp("SOLUTIONS(x/(2*x - 8) + (x - 6)/(x - 4) = 3/2, [x])") == "[[@1]]"
    assert simp("SOLUTIONS([x + 3*y = 1, 2*x + 6*y = 3], [x, y])") == "[]"


def test_solutions_of_an_underdetermined_system_is_a_parametric_row():
    assert simp("SOLUTIONS(2*x + 6*y = 2 AND 3*x = 3 - 9*y, [x, y])") == (
        "[[@1, 1/3 - @1/3]]"
    )
    assert simp("SOLUTIONS([x + y = 1], [x, y])") == "[[@1, 1 - @1]]"
    assert simp("SOLUTIONS([x - y + 3*z = 10 AND 2*x + 4*y + 3*z = 2], [x, y, z])") == (
        "[[@1, -@1/5 - 8/5, 14/5 - 2*@1/5]]"
    )


def test_solutions_is_an_ordinary_vector():
    assert elements("VECTOR(1/k, k, SOLUTIONS(x^2 - 5*x + 6, x))") == {"1/2", "1/3"}
    assert simp("SELECT(x > 0, x, SOLUTIONS(x^2 = 4, x))") == "[2]"
    text = "FIRST(SOLUTIONS(a = 3 AND b = -3.2 AND c = #e + 0.5*#i, [a, b, c]))"
    assert simp(text) == "[3, -16/5, #e + #i/2]"
    assert simp(
        "[VARIABLES(a = 3 AND b = 7), (SOLUTIONS(a = 3 AND b = 7,"
        " VARIABLES(a = 3 AND b = 7))) SUB 1]"
    ) == "[[a, b], [3, 7]]"


def test_solutions_needs_a_variable():
    assert simp("SOLUTIONS(x^2 = 4)") == "SOLUTIONS(x^2 = 4)"


# -- numeric solving ------------------------------------------------------------

TEN = Context(precision_digits=10, notation_digits=10)


NUMERIC = [
    (
        "NSOLVE(x^5 - 2*x^3 + 4*x^2 + 2*x - 3 = 0, x)",
        {
            "x = 1.013396467 - 1.152395734*#i",
            "x = 1.013396467 + 1.152395734*#i",
            "x = 0.7265501430",
            "x = -1.753343077",
            "x = -1",
        },
    ),
    (
        "NSOLVE(x^5 - 2*x^3 + 4*x^2 + 2*x - 3 = 0, x, Real)",
        {"x = 0.7265501430", "x = -1.753343077", "x = -1"},
    ),
    ("NSOLVE(x*(x - 1)*(x + 3)*(3*x - 4), x)", {
        "x = 1.333333333", "x = -3", "x = 1", "x = 0"
    }),
    ("NSOLVE(x^5 + x + 1 = 0, x, Real)", {"x = -0.7548776662"}),
    ("NSOLVE(x^3 - 3*x + 1, x)", {
        "x = -1.879385241", "x = 0.3472963553", "x = 1.532088886"
    }),
    ("NSOLVE((6*k + 1)*(12*k + 1)*(18*k + 1) = 1000, k, Real)", {"k = 0.8165433244"}),
    (
        "NSOLVE(z^4 - 20*z^3 - 66*z^2 + 1420*z - 2315"
        " - #i*(24*z^3 - 340*z^2 + 736*z + 1100), z)",
        {"z = 8 + 9*#i", "z = 6 + 7*#i", "z = 4 + 5*#i", "z = 2 + 3*#i"},
    ),
    ("NSOLVE(w^2 - 1.360404999*w + 0.2393721784, w, Real)", {
        "w = 1.152752244", "w = 0.2076527540"
    }),
    ("NSOLVE(0.7071067811*x = 0.3535533904, x)", {"x = 0.4999999997"}),
    ("NSOLVE(x^4 - 4 = 0, x, Real)", {"x = -1.414213562", "x = 1.414213562"}),
    ("NSOLVE(x^4 - 4 = 0, x, -10, 10)", {"x = -1.414213562", "x = 1.414213562"}),
    ("NSOLVE((x - pi)^4 = 0, x, 3, 4)", {"x = 3.141592653"}),
    (
        "NSOLVE(x^4 - 4*pi*x^3 + 6*pi^2*x^2 - 4*pi^3*x + pi^4 = 0, x, 3, 4)",
        {"x = 3.141592653"},
    ),
    ("NSOLVE(#e^x*(x - 5) + 5 = 0, x)", {"x = 0"}),
    ("NSOLVE(#e^x*(x - 5) + 5 = 0, x, 1, 10)", {"x = 4.965114231"}),
    ("NSOLVE(SIN(x) = 1 - x/6, x, 0, 3)", {"x = 0.9885669796"}),
    ("NSOLVE(SIN(x) = 1 - x/6, x, 1, 3)", {"x = 2.523600393"}),
    ("NSOLVE(TAN(x) = 2*x, x, 0.1, 10)", {"x = 1.165561185"}),
    ("NSOLVE(3*x*COS(x) - SIN(x) = 0, x, 1, 3)", {"x = 1.324194449"}),
    ("NSOLVE(x^(2/3) - 2*x^(1/3) - 35 = 0, x, -1000, 0)", {"false"}),
    ("NSOLVE(x^(2/3) - 2*x^(1/3) - 35 = 0, x, Real)", {"x = 343"}),
    ("NSOLVE(1 = x*#e^x, x)", {"x = 0.5671432904"}),
    ("NSOLVE(#e^x + 1 = 0, x)", {"false"}),
    ("NSOLVE(1/x = 0, x, -1, 1)", {"false"}),
    ("NSOLVE(0 = g*75/15*(1 - #e^(-15*0/75)) + c, c, Real)", {"c = 0"}),
]


@pytest.mark.parametrize(("text", "expected"), NUMERIC, ids=named)
def test_nsolve_answers_with_numbers(text, expected):
    assert disjuncts(text, TEN) == expected


def test_distinct_polynomial_roots_can_round_to_the_same_number():
    # 1 ± SQRT(2)/10^14, like the close pairs in poly_roots.dfw.
    assert simp("NSOLUTIONS(10^28*(x-1)^2-2, x)", TEN) == "[1, 1]"
    assert simp("NSOLVE(10^28*(x-1)^2-2, x)", TEN) == "x = 1 OR x = 1"
    assert simp("NSOLVE((10^28*(x-1)^2-2)*(x-1), x)", TEN) == "x = 1 OR x = 1 OR x = 1"
    assert simp("NSOLUTIONS(10^28*(x-1)^2-2, x, 0, 1)", TEN) == "[1]"
    assert simp("NSOLUTIONS((x-1)^2, x)", TEN) == "[1]"
    assert simp("NSOLVE((x-1)^2, x)", TEN) == "x = 1"


@pytest.mark.parametrize(
    "polynomial, expected",
    [
        ("x^2-2*x*LN(6)+(LN(2)+LN(3))^2", "[1.791759469]"),
        (
            "x^2-2*x*LN(6)+(LN(2)+LN(3))^2-10^(-60)",
            "[1.791759469, 1.791759469]",
        ),
        ("x^2-(LN(6)+LN(2)+LN(3))*x+LN(6)*(LN(2)+LN(3))", "[1.791759469]"),
        (
            "x^2-(ATAN(2)+pi/2-ATAN(1/2))*x+ATAN(2)*(pi/2-ATAN(1/2))",
            "[1.107148717]",
        ),
        ("(x-TAN(1))*(x-SIN(1)/COS(1))*(x-1)", "[1, 1.557407724]"),
        (
            (
                "x^3-(SIN(2)+2*SIN(1)*COS(1)+3)*x^2"
                "+(2*SIN(2)*SIN(1)*COS(1)+3*SIN(2)+6*SIN(1)*COS(1))*x"
                "-6*SIN(2)*SIN(1)*COS(1)"
            ),
            "[0.9092974268, 3]",
        ),
        ("(x-LN(6))*(x-LN(2)-LN(3)-10^(-30))", "[1.791759469, 1.791759469]"),
        (
            "x^2-(SQRT(2)^SQRT(2)+2^(SQRT(2)/2))*x+SQRT(2)^SQRT(2)*2^(SQRT(2)/2)",
            "[1.632526919]",
        ),
    ],
)
def test_numeric_roots_reconcile_exact_coefficient_identities(polynomial, expected):
    assert simp(f"NSOLUTIONS({polynomial}, x)", TEN) == expected


def test_expansion_into_multiple_angles_can_hide_a_repeated_factor():
    expanded = "EXPAND((x-SIN(1))^2*(x-COS(1)))"
    assert simp(f"NSOLUTIONS({expanded}, x)", TEN) == "[0.5403023058, 0.8414709848]"
    assert simp(f"NSOLUTIONS({expanded}, x, 3/5, 1)", TEN) == "[0.8414709848]"
    fifth = "EXPAND((x-SIN(1))^2*(x-COS(1))^2*(x-2))"
    assert simp(f"NSOLUTIONS({fifth}, x)", TEN) == "[0.5403023058, 0.8414709848, 2]"
    cube = "x^3 - 3*x^2*SIN(1) + 3*x*(1 - COS(1)^2) - SIN(1)^3"
    assert simp(f"NSOLUTIONS({cube}, x, Real)", TEN) == "[0.8414709848]"


@pytest.mark.parametrize("command", ["SOLVE", "NSOLVE"])
def test_logical_operators_see_the_disjunction_of_roots(command):
    roots = f"{command}(x^2-1, x)"
    assert simp(f"NOT {roots}", TEN) == "x /= -1 AND x /= 1"
    for operation in ("XOR x = 2", "IMP x > 0", "IFF x = 2"):
        assert simp(f"{roots} {operation}", TEN) == simp(
            f"(x = -1 OR x = 1) {operation}", TEN
        )


def test_logic_combines_repeated_equations_in_a_rounded_answer():
    roots = "NSOLVE(10^28*(x-1)^2-2, x)"
    assert simp(f"NOT {roots}", TEN) == "x /= 1"
    assert simp(f"{roots} XOR x = 2", TEN) == "x = 1 OR x = 2"


def test_a_double_root_can_depend_on_a_trigonometric_identity():
    square = "x^2 - 2*x*SIN(1) + 1 - COS(1)^2"
    assert simp(f"NSOLUTIONS({square}, x)", TEN) == "[0.8414709848]"
    assert simp(f"NSOLVE({square}, x, 0, 1)", TEN) == "x = 0.8414709848"
    assert simp(f"NSOLUTIONS({square}, x, 1, 2)", TEN) == "[]"
    assert simp(f"NSOLUTIONS({square} - 10^(-30), x, Real)", TEN) == (
        "[0.8414709848, 0.8414709848]"
    )
    assert simp(f"NSOLUTIONS({square} + 10^(-30), x, Real)", TEN) == "[]"


def test_nsolutions_answers_with_a_vector_of_numbers():
    assert elements("NSOLUTIONS(x*(x - 1)*(x + 3)*(3*x - 4), x)", TEN) == {
        "0", "1", "-3", "1.333333333"
    }
    assert elements("NSOLUTIONS(20*b^3 - 54*b^2 - 114*b + 200, b)", TEN) == {
        "1.329420146", "-2.141669350", "3.512249203"
    }
    assert elements("NSOLUTIONS(x^3 + 3*x^2 - 4*x + 10, x)", TEN) == {
        "-4.417802089", "0.7089010446 + 1.327037430*#i", "0.7089010446 - 1.327037430*#i"
    }
    assert simp("NSOLUTIONS(#e^x + 1 = 0, x)", TEN) == "[]"
    # The roots come in SOLUTIONS' order, with or without bounds.
    assert simp("NSOLUTIONS(x^3 - x = 0, x)") == "[-1, 0, 1]"
    assert simp("NSOLUTIONS(x^3 - x = 0, x, -2, 2)") == "[-1, 0, 1]"
    assert simp("NSOLUTIONS(x^3 - 1 = 0, x)", TEN) == (
        "[1, -0.5 + 0.8660254037*#i, -0.5 - 0.8660254037*#i]"
    )
    assert simp("NSOLUTIONS((x - 1)^2*(x + 2) = 0, x)") == "[-2, 1]"
    # NSOLVE lists them in the same order, as SOLVE does.
    assert simp("NSOLVE(x^3 - x = 0, x)") == "x = -1 OR x = 0 OR x = 1"
    assert simp("NSOLVE(x^3 - x = 0, x, -2, 2)") == "x = -1 OR x = 0 OR x = 1"
    assert simp("NSOLUTIONS((x^2 - 2)*(x^2 - 6*x + 7), x)", TEN) == (
        "[-1.414213562, 1.414213562, 1.585786437, 4.414213562]"
    )
    assert simp("NSOLUTIONS(x^3 - 3*x + 1, x)", TEN) == (
        "[-1.879385241, 0.3472963553, 1.532088886]"
    )
    assert simp("CEILING(NSOLUTIONS(1 - (5/6)^x = 0.9, x))") == "[13]"
    text = "CEILING(RHS(NSOLVE((6*k + 1)*(12*k + 1)*(18*k + 1) = 1000, k, Real)))"
    assert simp(text) == "1"


def test_nsolve_in_bounds_finds_the_roots_there():
    text = "VECTOR(NSOLUTIONS(1.5*x*COS(x) - SIN(x)/2 = 0, x, a, a + 1), a, [1, 2, 4, 7])"
    assert simp(text, TEN) == "[[1.324194449], [], [4.640683630], [7.811334475]]"
    text = (
        "APPEND(VECTOR(NSOLUTIONS(1.5*x*COS(x) - SIN(x)/2 = 0, x, a, a + 1), a, "
        "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))"
    )
    assert simp(text, TEN) == "[0, 1.324194449, 4.640683630, 7.811334475]"


def test_nsolve_keeps_a_polynomial_root_at_a_bound():
    """Whether a root lies in the bounds is decided exactly, not on rounded values."""
    assert simp("NSOLVE(x^2 = 2, x, SQRT(2), 3)", TEN) == "x = 1.414213562"
    assert simp("NSOLVE(x^2 = 2, x, 0, SQRT(2))", TEN) == "x = 1.414213562"
    assert simp("NSOLVE(x^3 = 3, x, 3^(1/3), 2)", TEN) == "x = 1.442249570"
    assert simp("NSOLVE(x^2 = 2, x, SQRT(2) + 10^-40, 3)", TEN) == "false"
    assert simp("NSOLVE(x^2 - pi^2 = 0, x, -4, -pi)", TEN) == "x = -3.141592653"
    assert disjuncts(
        "NSOLVE(x^2 - (SQRT(2) + SQRT(3))*x + SQRT(6) = 0, x, SQRT(2), SQRT(3))", TEN
    ) == {"x = 1.414213562", "x = 1.732050807"}


def test_nsolve_finds_the_roots_of_a_widely_scaled_polynomial():
    """Real roots come from exact isolation, refined relative to their size."""
    assert disjuncts("NSOLVE(x^2/10^200 + x - 1 = 0, x)", TEN) == {
        "x = -10^200", "x = 1"
    }
    assert disjuncts("NSOLVE(x^2 - 10^120*x + 1 = 0, x)", TEN) == {
        "x = 1.000000000*10^-120", "x = 10^120"
    }


def test_nsolve_gives_a_nonreal_root_its_imaginary_part_however_small():
    """The real roots are counted exactly, so a root that isn't one keeps its
    imaginary part, to the digits shown: a polynomial of degree 4 has four roots."""
    assert disjuncts("NSOLVE((x^2 - 2)^2 + 10^-60 = 0, x)", TEN) == {
        "x = -1.414213562 - 3.535533905*10^-31*#i",
        "x = -1.414213562 + 3.535533905*10^-31*#i",
        "x = 1.414213562 - 3.535533905*10^-31*#i",
        "x = 1.414213562 + 3.535533905*10^-31*#i",
    }
    assert disjuncts("NSOLVE(x^2 - 2*x + 1 + 10^-40 = 0, x)", TEN) == {
        "x = 1 - 1.000000000*10^-20*#i", "x = 1 + 1.000000000*10^-20*#i"
    }
    assert simp("NSOLVE(x^2 - 2*x + 1 + 10^-40 = 0, x, Real)", TEN) == "false"


def test_nsolve_finds_the_real_roots_of_a_polynomial_without_its_complex_ones():
    assert simp("NSOLVE(x^150 + x + 1 = 0, x, Real)", TEN) == "false"
    assert simp("NSOLVE(x^151 + x + 1 = 0, x, Real)", TEN) == "x = -0.9756864152"
    assert disjuncts("NSOLVE(x^3 - #i*x^2 - 2*x + 2*#i, x, Real)", TEN) == {
        "x = -1.414213562", "x = 1.414213562"
    }


def test_nsolve_tells_roots_apart_that_lie_closer_than_its_scan():
    """`SIN(x^2) = #e^x` has pairs of roots about 0.00015 apart near each zero of
    `SIN(x^2)`; between them the scan sees no sign change, interval arithmetic does."""
    assert simp("NSOLVE(SIN(x^2) - #e^x, x, -6.9, -6.8)", TEN) == "x = -6.864608198"
    assert simp("NSOLVE(SIN(x^2) - #e^x, x, -7, -6.5)", TEN) == "x = -6.864608198"


def test_nsolve_finds_its_root_to_every_digit_asked_for():
    context = Context(precision_digits=40, notation_digits=40)
    assert simp("NSOLVE(1 = x*#e^x, x)", context) == (
        "x = 0.5671432904097838729999686622103555497538"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("NSOLVE(x^x = 100, x)", "x = 3.597285023"),
        ("NSOLVE(x^x = 100, x, 1, 10)", "x = 3.597285023"),
        ("NSOLVE(24^x = 100, x, 0, 5)", "x = 1.449053550"),
        ("NSOLVE(FLOOR(x^x) + x = 103.6, x, 1, 10)", "x = 3.6"),
        ("NSOLVE(x^x = 27, x, 1, 10)", "x = 3"),
    ],
    ids=named,
)
def test_nsolve_takes_a_variable_power_at_any_point(text, expected):
    """The points tried are fractions with long denominators, and a power of one to
    another is evaluated, never written out as a product of roots of its factors."""
    assert simp(text, TEN) == expected


def test_a_power_at_a_point_is_exact_where_its_exponent_is_simple():
    digits = TEN.precision_digits + 5
    quarter = X**X - sp.sqrt(2) / 2
    assert solving._value_at(quarter, X, 0.25, digits).sign == 0
    # 135 is 3^3*5, whose factors' powers have no large common root.
    point = sp.Rational(3 * 2**88 + 1, 2**90)
    value = solving._value_at(135**X - 39, X, point, digits)
    assert value.sign == 1
    assert abs(value.size - (mpmath.mpf(135) ** 0.75 - 39)) < 1e-9
    # Not real: a negative number to a fraction with an even denominator.
    assert solving._value_at(X**X - 1, X, -point, digits) is None


def test_nsolve_answers_false_only_where_it_proves_there_is_no_root():
    """A search that finds nothing proves nothing, so the call stays; interval
    arithmetic proves that `COS(x) - x` has no root below -5, and the imaginary part
    of `x^(2/3) - 2*x^(1/3) - 35` that it has none below 0."""
    assert simp("NSOLVE(COS(x) = x, x, -inf, -5)", TEN) == "false"
    assert simp("NSOLVE(x^(2/3) - 2*x^(1/3) = 35, x, -10, 0)", TEN) == "false"
    assert simp("NSOLVE(#e^(-x) = 0, x)", TEN) == "NSOLVE(#e^(-x) = 0, x)"
    assert simp("NSOLUTIONS(#e^(-x) = 0, x)", TEN) == "[]"


async def test_the_solutions_of_an_equation_of_high_degree_are_shown_and_selected():
    """Their disjunction nests as deep as there are solutions, and is drawn and read
    back as one run, whose solutions are selected as siblings."""
    session = Session()
    session.author("SOLVE(x^400 = 12, x)")
    answer = await session.simplify("#1")
    assert answer.text.count(" OR ") == 399
    session.select_entry(1)
    assert session.move_right()
    assert session.move_last_sibling()
    assert session.highlighted_text == answer.text.rsplit(" OR ", 1)[1]


async def test_nsolve_evaluates_a_conditional_at_each_point_it_tries():
    """A user's function whose `IF` can't be decided for a symbolic argument is
    evaluated at the numbers the search substitutes."""
    session = Session(step_limit=-1)
    session.author("F(t) := IF(t < 0, 1 - F(-t), 1 - #e^(-t)/2)")
    answer = await session.simplify("NSOLVE(F(t) = 0.9, t)")
    assert answer.text == "t = 1.609437912"
    answer = await session.simplify("NSOLVE(F(t) = 0.1, t)")
    assert answer.text == "t = -1.609437912"


NUMERIC_STANDING = [
    "NSOLVE([3*x^2 + z - 10, x - 4*y^2 + 2*z + 10, x^2 + y^2 - 10], [x, y, z])",
    "NSOLVE(x^2 < 2, x)",
    "NSOLVE(x^2 = a, x)",
    "NSOLVE(SIN(x) = 0, x, 4, 3)",
    "NSOLUTIONS(x^2 = a, x)",
]


@pytest.mark.parametrize("text", NUMERIC_STANDING, ids=str)
def test_nsolve_takes_one_equation_in_one_variable(text):
    assert simp(text, state=word_mode()) == text


# -- approximate solving --------------------------------------------------------


APPROXIMATED = [
    (
        "APPROX(SOLVE(x^5 + x + 3 = 0, x))",
        {
            "x = -0.4753807566 - 1.129701725*#i",
            "x = -0.4753807566 + 1.129701725*#i",
            "x = 1.041879539 - 0.8228703381*#i",
            "x = 1.041879539 + 0.8228703381*#i",
            "x = -1.132997565",
        },
    ),
    (
        "APPROX(SOLVE(-2*x^3 + 4*x^2 + 2*x - 3 = 0, x))",
        {"x = 0.7703185293", "x = 2.139726157", "x = -0.9100446871"},
    ),
    ("APPROX(SOLVE(x^3 = 2*4^3, x, Real))", {"x = 5.039684199"}),
    (
        "APPROX(SOLVE(x^4 - 4 = 0, x))",
        {
            "x = -1.414213562*#i",
            "x = 1.414213562*#i",
            "x = -1.414213562",
            "x = 1.414213562",
        },
    ),
    ("APPROX(SOLVE(SIN(x) = 1 - x/6, x))", {"x = 0.9885669796"}),
    # A number is distributed over the sum it multiplies.
    (
        "APPROX(SOLVE(-2.97695*COS(s) - 0.243867*SIN(s) - 0.0936123*t - 8.99998, t))",
        {"t = -31.80084241*COS(s) - 2.605074333*SIN(s) - 96.14099856"},
    ),
]


@pytest.mark.parametrize(("text", "expected"), APPROXIMATED, ids=named)
def test_approximating_a_solve_approximates_its_solutions(text, expected):
    assert disjuncts(text, TEN) == expected


def test_approximate_precision_solves_numerically_where_solving_exactly_fails():
    context = TEN.with_precision(Precision.APPROXIMATE)
    assert simp("SOLVE(x^5 + x + 3 = 0, x, Real)", context) == "x = -1.132997565"
    assert elements("SOLUTIONS(-3*x^2 - 18*x + 1040 = 0, x)", context) == {
        "15.85912687", "-21.85912687"
    }
    assert simp("SOLVE(4*(4.64816) + 4*k = 40, k)", context) == "k = 5.35184"


def test_any_branch_solves_a_symbolic_power_whatever_the_base():
    # ODE.MTH's POLES finds the second singular point of the hypergeometric equation in
    # `(x - r)^k`. A power to an exponent not known to be positive is no zero factor.
    context = Context(branch=Branch.ANY)
    text = "-(x - r)*(1 - z*(x - r)^k)/(2*k*z*(x - r)^k) = 0"
    assert sol(text, ("x",), context) == ["x = (1/z)^(1/k) + r"]
    assert sol("x^k = z", ("x",), context) == ["x = z^(1/k)"]
    assert sol("x^k = z", ("x",)) == ["x^k - z = 0"]


def test_a_power_to_a_symbolic_exponent_stays_among_the_solutions_of_the_others():
    """Whether `t^(k - 1)` vanishes depends on the sign of `k - 1`."""
    text = "SOLVE(0 = DIF(COMB(n, k)*t^k*(1 - t)^(n - k), t), t)"
    assert disjuncts(text) == {"t = k/n", "t^(k - 1) = 0", "(1 - t)^(-k + n - 1) = 0"}
    text = "SOLUTIONS(0 = DIF(COMB(n, k)*t^k*(1 - t)^(n - k), t), t)"
    assert simp(text) == "[k/n]"


def test_a_system_whose_radical_roots_are_huge_is_solved_in_numbers():
    """The six Lagrange equations for the distance between an ellipse and a circle
    eliminate to a polynomial of degree 8 whose radical roots, of some 200 operations
    each, `solve` would substitute back for minutes. Under Approximate every part of
    the reduced basis is solved numerically, the points where the curves meet
    included."""
    lagrange = (
        "[2*x1*(l + 1) - 2*x2 = 0, 2*x2*(u + 1) - 2*x1 + 6*u = 0,"
        " 2*y1*(4*l + 1) - 2*y2 = 0, 2*y2*(u + 1) - 2*y1 - 4*u = 0,"
        " x1^2 + 4*y1^2 = 4, (x2 + 3)^2 + (y2 - 2)^2 = 49]"
    )
    context = Context(precision_digits=5, notation_digits=5).with_precision(
        Precision.APPROXIMATE
    )
    text = f"(SOLUTIONS({lagrange}, [x1, y1, x2, y2, l, u], Real)) COL [1, 2, 3, 4]"
    assert elements(text, context) == {
        "[1.9516, -0.21860, -9.3880, 4.8622]",
        "[-1.7254, 0.50570, -7.5427, 7.3257]",
        "[-1.7254, 0.50570, 1.5427, -3.3257]",
        "[1.9516, -0.21860, 3.3880, -0.86222]",
    }


def test_the_real_branch_takes_the_real_root_of_a_negative_number():
    real = Context(branch=Branch.REAL)
    text = "SOLVE(x^(2/3) - 2*x^(1/3) - 35 = 0, x, Real)"
    assert disjuncts(text, real) == {"x = 343", "x = -125"}
    assert disjuncts(text) == {"x = 343"}
    assert simp("SOLVE(x^(1/3) = -2, x)", real) == "x = -8"


def test_nsolve_on_the_real_branch_takes_the_real_root_of_a_negative_number():
    """The real root of a negative number is no proof of a root's absence there."""
    real = Context(branch=Branch.REAL, precision_digits=10, notation_digits=10)
    assert simp("NSOLVE(x^(1/3) = -2, x)", real) == "x = -8"
    assert simp("NSOLVE(x^(2/3) - 2*x^(1/3) = 35, x, -1000, 0)", real) == "x = -125"
    assert simp("NSOLVE(x^(1/5) + x^(2/5) = 2, x, -100, 0)", real) == "x = -32"
    assert simp("NSOLVE(x^(2/3) - 2*x^(1/3) = 35, x, -10, 0)", real) == "false"
    # On any branch a root of a negative number may be any of its roots.
    whichever = Context(branch=Branch.ANY, precision_digits=10, notation_digits=10)
    text = "NSOLVE(x^(1/3) = -2, x)"
    assert simp(text, whichever).startswith("NSOLVE(")


def test_a_declared_parameter_decides_a_conditional_solution():
    state = words()
    for declaration, expected in (
        ("x :epsilon Real [0, inf)", "y = x^2"),
        ("x :epsilon Real (-inf, 0)", "false"),
    ):
        name, domain = domain_of_node(parse(declaration, state))
        context = Context(domains={name: domain})
        assert simp("SOLVE(SQRT(y) = x, y)", context) == expected
    assert simp("SOLVE(SQRT(y) = x, y)") == "y = IF(x >= 0, x^2)"


def test_a_polynomial_system_is_solved_numerically_where_its_roots_have_no_radicals():
    """In Exact precision the solutions on the eliminating sextic stay as its reduced
    system; approximated, its roots are found and substituted back."""
    text = "SOLVE(x^2 + y^2 = 5 AND x^2 + z + y = 10 AND y^2 + x*z = 20, [x, y, z])"
    assert " = -366025" in simp(text)
    approximated = disjuncts(f"APPROX({text})")
    assert len(approximated) == 6
    assert (
        "x = -4.172073972 + 0.4309770664*#i AND y = 0.5089874532 + 3.532637573*#i"
        " AND z = -7.729447452 + 0.06349882973*#i"
    ) in approximated
    assert disjuncts(
        "APPROX(SOLVE(3*x^2 + z = 10 AND x - 4*y^2 + 2*z + 15 = 0 AND x^2 + y^2 = 8,"
        " [x, y, z]))"
    ) == {
        "x = -1 AND y = -2.645751311 AND z = 7",
        "x = -1 AND y = 2.645751311 AND z = 7",
        "x = 1.5 AND y = -2.397915761 AND z = 3.25",
        "x = 1.5 AND y = 2.397915761 AND z = 3.25",
    }


def test_a_numeric_solution_of_a_system_satisfies_every_equation():
    """A root of one equation of the reduced system, `b^2 + 2*b + c^2 = 0` with `c` a root
    of the quintic, need not satisfy the next one in the same unknowns: only the
    branches that solve all of them are solutions."""
    text = (
        "APPROX(SOLVE([2*a + b + c + d, a*(b + c + d) + b*(c + d - 1) + c*d,"
        " a*(b*(c + d) + c*d) + b*c*d + c, -a*b*c*d + d], [a, b, c, d], Real))"
    )
    assert elements(text) == {
        "a = 0 AND b = 0 AND c = 0 AND d = 0",
        "a = 1 AND b = -1 AND c = -1 AND d = 0",
        "a = 1 AND b = -2 AND c = 0 AND d = 0",
        "a = 1 AND b = -1.754877666 AND c = -0.5698402909 AND d = 0.3247179572",
        "a = 0.5651977173 AND b = -1.769292354 AND c = 0.6388969194 AND d = 0",
    }


def test_a_root_of_a_quotient_in_a_system_s_solution_is_simplified():
    """Substituting `d` into the second equation gives the root of an expanded quartic
    over `(r1 - r2)^2`; the solution is written as Simplify writes that root."""
    text = (
        "SOLVE(x = (2*d*(r1 - r2) + m^2 + r1^2 - r2^2)/(2*m) AND y = -SQRT((m^2 - r1^2"
        " + 2*r1*r2 - r2^2)*(4*d^2 + 4*d*(r1 + r2) - m^2 + r1^2 + 2*r1*r2 + r2^2))/(2*m),"
        " [y, d])"
    )
    assert simp(text) == (
        "y = -SQRT((m - r1 + r2)*(m + r1 - r2)*(2*x - m + r1 - r2)*(2*x - m - r1 + r2))"
        "*SIGN(m)/(2*ABS(r1 - r2)) AND d = (2*m*x - m^2 - r1^2 + r2^2)/(2*(r1 - r2))"
    )


def test_a_linear_system_in_functions_of_a_parameter_is_solved_in_their_identities():
    text = (
        "SOLUTIONS(r*COS(phi) = 2*c*COS(phi)^2 - c AND r*SIN(phi) = 2*c*SIN(phi)*COS(phi)"
        " - c*SIN(phi)/COS(phi), [r, x])"
    )
    assert simp(text) == "[[c*(2*COS(phi) - 1/COS(phi)), @1]]"


MANUAL = [
    ("(2*x - 3 = 5) + 3", "2*x = 8"),
    ("(2*x = 8)/2", "x = 4"),
    ("(x^2 + 5*x + 6 = 0) - 6", "x^2 + 5*x = -6"),
    ("#e^(LN(x) = 5)", "x = #e^5"),
    ("(3*x - 4 = 5 + 8*x) - 8*x", "-5*x - 4 = 5"),
    ("(-5*x = 9)/(-5)", "x = -9/5"),
    ("LN(#e^(x + 3) = 5)", "x + 3 = LN(5)"),
    ("((x + 1)^(1/3) = 8 - x)^3", "x + 1 = (8 - x)^3"),
    ("(2^(2 - x) + 3 = 9) - 3", "2^(2 - x) = 6"),
    # Squaring adds a solution; nothing checks it.
    ("(SQRT(x) = -1)^2", "x = 1"),
]


@pytest.mark.parametrize(("text", "expected"), MANUAL, ids=str)
def test_an_equation_is_solved_by_hand_by_operating_on_both_sides(text, expected):
    assert simp(text) == expected


# -- equations between statements ------------------------------------------------


def test_an_equation_between_two_equations_is_their_equivalence():
    """Equal truth values: both hold or neither does. `SOLUTIONS` lists the points where
    both hold; where neither does, a region in both variables, nothing is solved."""
    assert simp("(1 = 1) = (2 = 3)") == "false"
    assert simp("(1 = 1) /= (2 = 3)") == "true"
    assert simp("SOLUTIONS((y = 2*x) = (y = 3 - x), [x, y])") == "[[1, 2]]"
    assert simp("SOLUTIONS(x /= 1, x)") == "SOLUTIONS(x /= 1, x)"


async def test_an_equation_between_two_equations_passed_as_arguments():
    """An intersection program written with `l1 = l2` for two lines."""
    session = Session(step_limit=-1)
    session.author("InputMode := Word")
    session.author("IP(l1, l2) := (SOLUTIONS(l1 = l2, [x, y])) SUB 1")
    answer = await session.simplify("IP(y = 2*x, y = 3 - x)")
    assert answer.text == "[1, 2]"


async def test_solutions_leave_out_the_zeros_of_a_denominator_through_its_values():
    # The divisors are read with the values of their names: `x - a` vanishes at a
    # solution of the numerator when a is 1.
    session = Session()
    session.author("a := 1")
    answer = await session.simplify("SOLUTIONS((x^2 - 1)/(x - a) = 0, x)")
    assert answer.text == "[-1]"


def test_solutions_of_a_conjunction_holding_a_solve_answer():
    # The solve answer's equations, in their order, are a conjunction like any other.
    assert simp("SOLUTIONS(p = 8 AND SOLVE([a = 2, c = 3], [a, c]), [a, c, p])") == (
        "[[2, 3, 8]]"
    )


def test_a_root_next_to_an_end_where_the_equation_is_undefined():
    # The piece next to 0, where the residual is undefined, is scanned again until the
    # root at 10^-6 is bracketed.
    assert simp("NSOLVE((x - 10^(-6))/x, x, 0, 1)") == "x = 10^-6"


def test_a_point_where_evaluating_fails_is_where_the_equation_is_undefined():
    # Evaluating `GAMMA` at its pole raises; the scan steps over the point.
    assert simp("NSOLVE(GAMMA(x) = 5, x, 0, 10)", TEN) == "x = 0.1844872755"
    assert simp("NSOLVE(x! = 5, x, -1, 10)", TEN) == "x = -0.8155127244"


def test_a_value_too_small_for_a_float_keeps_its_sign():
    # Left of -745 `#e^x` is below the smallest float, and the residual still negative:
    # no sign change, and no root.
    assert simp("NSOLVE(#e^x*(x - 1000000) = 0, x)", TEN).startswith("NSOLVE(")
    assert simp("NSOLVE(-#e^x = 0, x)", TEN).startswith("NSOLVE(")
    assert simp("NSOLVE(#e^(-x^2)*(x - 50) = 0, x)", TEN) == "x = 50"
    assert simp("NSOLVE(#e^(-x^2)*(x - 50) = 0, x, 0, 100)", TEN) == "x = 50"
    assert simp("SOLVE(#e^(-x^2)*(x - 50 + SIN(x)) = 0, x)", APPROXIMATE) == (
        "x = 50.13254562"
    )


def test_a_zero_of_a_float_evaluation_is_no_root_until_proved():
    # In floats `SQRT(x^2 + 10^40)` is 10^20 at every point of the scan; exactly, it is
    # 10^20 + 10^-10 only at +-141421.3562, beyond the search.
    answer = simp("NSOLVE(SQRT(x^2 + 10^40) = 10^20 + 10^-10, x)", TEN)
    assert answer.startswith("NSOLVE(")
    assert simp("NSOLVE(SQRT(x^2 + 10^40) = 10^20 + 10^-10, x, 0, 10^6)", TEN) == (
        "x = 1.414213562*10^5"
    )


def test_a_jump_across_zero_is_no_root():
    assert simp("NSOLVE(IF(x < 1, x - 2, 10^-6) = 0, x)", TEN).startswith("NSOLVE(")
    assert simp("NSOLVE((FLOOR(x) + 1/2)*#e^(-40) = 0, x)", TEN).startswith("NSOLVE(")
    # With bounds the variable is real, and the equation is decided before any search.
    assert simp("NSOLVE(FLOOR(x) = 1/2, x, 0, 3)", TEN) == "false"
    assert simp("NSOLVE(FLOOR(x) = 1/2, x)", TEN).startswith("NSOLVE(")


def test_a_search_undefined_on_many_short_intervals_ends():
    # Each piece next to where `SIN(x) < 0` is scanned again; the search's budget of
    # evaluations stops it long before the last window.
    assert simp("NSOLVE(SQRT(SIN(x)) = 2, x)", TEN) == "NSOLVE(SQRT(SIN(x)) = 2, x)"


def test_a_root_near_zero_has_all_its_digits():
    assert simp("NSOLVE(SIN(x) = 10^-30, x, -1, 1)", TEN) == "x = 1.000000000*10^-30"
    assert simp("NSOLVE(#e^x - 1 = 10^-20, x)", TEN) == "x = 1.000000000*10^-20"
    assert simp("NSOLVE(x*#e^x = 10^-30, x, -1, 1)", TEN) == "x = 1.000000000*10^-30"


def test_a_root_where_the_residual_cancels_to_many_digits():
    # The residual is x^5/120 and some: at 10^-5 its terms cancel to 25 digits.
    assert simp("NSOLVE(SIN(x) - x + x^3/6 = 0, x, -1, 2)", TEN) == "x = 0"


X = sp.Symbol("x", real=True)


def bisected(residual, low, high):
    """What NSOLVE's bisection makes of `residual` between `low` and `high`."""
    return solving._bisect(residual, X, low, high, TEN)


def test_the_bisection_narrows_a_sign_change_to_a_root():
    assert bisected(X**2 - 2, 1.0, 2.0) == sp.Rational(275807, 195025)
    assert bisected(sp.sin(X), -1.0, 2.0) == 0
    # The product's values are far below the smallest float.
    assert bisected(sp.exp(-(X**2)) * (X - 50), 40.0, 61.0) == 50
    assert bisected(-sp.exp(X), -900.0, -800.0) is None


def test_the_bisection_rejects_a_pole_and_a_jump():
    assert bisected(1 / (X - 1), 0.0, 3.0) is None
    assert bisected(sp.tan(X), 1.0, 2.0) is None
    jump = sp.Piecewise((X - 2, X < 1), (sp.Rational(1, 10**6), True))
    assert bisected(jump, 0.0, 3.0) is None
    assert bisected((sp.floor(X) + sp.S.Half) * sp.exp(-40), -0.5, 0.5) is None


def test_the_scan_takes_from_doubles_only_the_signs_they_settle():
    points = [-2.0, -1.0, 0.0, 1.0, 2.0]
    # At 1 the value is 0, which sympy decides.
    assert solving._quick_signs(X - 1, X, points) == {0: -1, 1: -1, 2: -1, 4: 1}
    # Not real below 0.
    expected = {0: None, 1: None, 2: -1, 4: 1}
    assert solving._quick_signs(sp.sqrt(X) - 1, X, points) == expected
    # The value is below the smallest double at -2 and 2, and at -1 and 1 its terms
    # cancel to more digits than a double holds.
    tiny = sp.exp(-1000 * X**2) - sp.Integer(10) ** -400
    assert solving._quick_signs(tiny, X, points) == {2: 1}
    near = sp.exp(X) - sp.exp(sp.Integer(1)) + sp.Integer(10) ** -17
    assert 3 not in solving._quick_signs(near, X, points)


def test_the_scan_leaves_to_sympy_what_doubles_cannot_evaluate():
    assert solving._quick_signs(sp.Function("g")(X) - 1, X, [0.0, 1.0]) == {}


def test_a_point_is_a_root_if_a_sign_change_beside_it_narrows_to_one():
    digits = TEN.precision_digits + 5
    assert solving._vanishing(sp.sin(X), X, sp.Float(sp.pi.evalf(20), 20), digits)
    assert not solving._vanishing(sp.sin(X), X, sp.Float(3.1, 20), digits)
    jump = sp.Piecewise((X - 2, X < 1), (sp.Rational(1, 10**6), True))
    assert not solving._vanishing(jump, X, sp.Float(1, 20), digits)


def test_refining_an_interval_isolates_its_root_past_another_at_an_end():
    # `Poly.intervals` gives `(0, 0)` for the root at 0 and `(0, 1/3)` and `(-1/3, 0)`
    # for its neighbors near +-0.208, so an end of an interval may be another root.
    polynomial = sp.Poly(sp.chebyshevt(15, X), X)
    tolerance = sp.Rational(1, 10**15)
    root = sp.cos(sp.Rational(13, 30) * sp.pi)
    for low, high, near in [(0, sp.Rational(1, 3), root), (sp.Rational(-1, 3), 0, -root)]:
        first, last = solving._refined(polynomial, sp.S(low), sp.S(high), tolerance)
        assert first < near < last
        assert polynomial.eval(first) != 0 and polynomial.eval(last) != 0
        assert last - first <= abs(first) * tolerance
    assert solving._refined(polynomial, sp.S(0), sp.S(0), tolerance) == (0, 0)
    found = solving._real_intervals(polynomial, EXACT)
    assert len(found) == 15
    assert all(found[i][1] < found[i + 1][0] for i in range(14))


def test_a_candidate_offered_under_a_condition_holds_where_its_parameter_allows():
    assert simp("SOLVE(t + 2*SQRT(v) = 24, v)") == "v = IF(t <= 24, (t - 24)^2/4)"


def test_a_candidate_holds_on_the_side_of_zero_where_its_root_is_written():
    # The candidate leaves the root of a perfect square, the absolute value of what is
    # squared, whose sign decides it.
    assert simp("SOLUTIONS(LN(SQRT(v) - x) = k, v)") == (
        "[IF(#e^k + x >= 0, (#e^k + x)^2)]"
    )
    # `LN(x)` is real only where `x > 0`.
    assert simp("SOLUTIONS(-LN(SQRT(x^2 + 4*v) - x) = LN(x) + k, v)") == (
        "[IF(x > 0, #e^(-k)*(#e^(-k) + 2*x^2)/(4*x^2))]"
    )
    # The real candidates hold for `x >= 0`, the complex ones, where `v^2 + 1` is a
    # cube root of unity times `ABS(x)^(2/3)`, for `x <= 0`.
    assert simp("SOLUTIONS((v^2 + 1)^(3/2) = x, v)") == (
        "[IF(x >= 0, -SQRT(x^(2/3) - 1)), IF(x >= 0, SQRT(x^(2/3) - 1)), "
        "IF(x <= 0, -SQRT(2)*SQRT(-(-x)^(2/3) - 2 - SQRT(3)*#i*(-x)^(2/3))/2), "
        "IF(x <= 0, SQRT(2)*SQRT(-(-x)^(2/3) - 2 - SQRT(3)*#i*(-x)^(2/3))/2), "
        "IF(x <= 0, -SQRT(2)*SQRT(-(-x)^(2/3) - 2 + SQRT(3)*#i*(-x)^(2/3))/2), "
        "IF(x <= 0, SQRT(2)*SQRT(-(-x)^(2/3) - 2 + SQRT(3)*#i*(-x)^(2/3))/2)]"
    )
    # At `x = 0` the candidates are undefined, though the equation evaluates to 0.
    assert simp("SOLUTIONS(x - 2/(v^2 + 1)^(3/2) = 0, v)") == (
        "[IF(x > 0, -SQRT((2^(2/3) - x^(2/3))/x^(2/3))), "
        "IF(x > 0, SQRT((2^(2/3) - x^(2/3))/x^(2/3))), "
        "IF(x < 0, -SQRT(2)*SQRT(-(2*(-x)^(2/3) + 2^(2/3) + SQRT(3)*2^(2/3)*#i)"
        "/(-x)^(2/3))/2), "
        "IF(x < 0, SQRT(2)*SQRT(-(2*(-x)^(2/3) + 2^(2/3) + SQRT(3)*2^(2/3)*#i)"
        "/(-x)^(2/3))/2), "
        "IF(x < 0, -SQRT(2)*SQRT(-(2*(-x)^(2/3) + 2^(2/3) - SQRT(3)*2^(2/3)*#i)"
        "/(-x)^(2/3))/2), "
        "IF(x < 0, SQRT(2)*SQRT(-(2*(-x)^(2/3) + 2^(2/3) - SQRT(3)*2^(2/3)*#i)"
        "/(-x)^(2/3))/2)]"
    )
    assert simp("SOLUTIONS(SQRT(v^2 + 1) = x, v)") == (
        "[IF(x >= 0, -SQRT(x^2 - 1)), IF(x >= 0, SQRT(x^2 - 1))]"
    )


def test_a_principal_power_of_a_root_of_unity_is_decided_exactly():
    # `v^(5/2)` is real for `v` at an angle of 0 or `+-4*pi/5` where `x >= 0`, and at
    # `+-2*pi/5` where `x <= 0`.
    assert simp("SOLVE(x = v^(5/2), v)") == (
        "v = IF(x >= 0, x^(2/5))"
        " OR v = IF(x >= 0, -(SQRT(5) + 1 - SQRT(2)*#i*SQRT(5 - SQRT(5)))*x^(2/5)/4)"
        " OR v = IF(x >= 0, -(SQRT(5) + 1 + SQRT(2)*#i*SQRT(5 - SQRT(5)))*x^(2/5)/4)"
        " OR v = IF(x <= 0, (SQRT(5) - 1 + SQRT(2)*#i*SQRT(SQRT(5) + 5))*(-x)^(2/5)/4)"
        " OR v = IF(x <= 0, (SQRT(5) - 1 - SQRT(2)*#i*SQRT(SQRT(5) + 5))*(-x)^(2/5)/4)"
    )
    assert simp("SOLVE(x = v^(7/2), v)") == (
        "v = IF(x >= 0, x^(2/7))"
        " OR v = IF(x >= 0, -(COS(3*pi/7) - #i*SIN(3*pi/7))*x^(2/7))"
        " OR v = IF(x >= 0, -(COS(3*pi/7) + #i*SIN(3*pi/7))*x^(2/7))"
        " OR v = IF(x <= 0, -(COS(pi/7) - #i*SIN(pi/7))*(-x)^(2/7))"
        " OR v = IF(x <= 0, -(COS(pi/7) + #i*SIN(pi/7))*(-x)^(2/7))"
        " OR v = IF(x <= 0, (COS(2*pi/7) + #i*SIN(2*pi/7))*(-x)^(2/7))"
        " OR v = IF(x <= 0, (COS(2*pi/7) - #i*SIN(2*pi/7))*(-x)^(2/7))"
    )


def test_a_candidate_at_a_point_where_another_gives_its_value_is_dropped():
    # The cube roots of unity times `x^(4/3)` are solutions only at `x = 0`, where they
    # are 0, as `x^(4/3)` is.
    assert simp("SOLVE(x = v^(3/4), v)") == "v = IF(x >= 0, x^(4/3))"


def test_an_integral_to_infinity_is_no_infinite_side():
    # Its limit is infinite, not its value; a case of a conditional may be infinite.
    assert simp("SOLVE(y = INT(#e^(-s*t), t, 0, inf), y)") == "y = IF(s > 0, 1/s, inf)"
    assert (
        simp("SOLUTIONS(2*y = INT(#e^(-s*t)*SIN(t), t, 0, inf), y)")
        == "[IF(s > 0, 1/(s^2 + 1), INT(#e^(-s*t)*SIN(t), t, 0, inf))/2]"
    )
    assert simp("SOLVE(TAN(2*a) = 4/0, a)") == "false"


def test_a_root_isolated_in_several_parameters_gives_guarded_solutions():
    # Each root of the square solves the equation where the side the root equals is
    # not negative: here at a = b = 1, x = 2, y = 3 only the second does.
    assert simp("SOLVE(SQRT(k^2 + b) = y - k*x, k)") == (
        "k = IF((x*SQRT(b*x^2 + y^2 - b) - y)/((x + 1)*(x - 1)) >= 0, "
        "(x*y - SQRT(b*x^2 + y^2 - b))/((x + 1)*(x - 1))) OR "
        "k = IF((x*SQRT(b*x^2 + y^2 - b) + y)/((x + 1)*(x - 1)) <= 0, "
        "(SQRT(b*x^2 + y^2 - b) + x*y)/((x + 1)*(x - 1)))"
    )


def test_a_root_equal_to_a_complex_side_is_solved_where_the_side_is_principal():
    # `SQRT(P) = Q` holds where `P = Q^2` and `Q` is in the range of the principal root:
    # its real part is positive, or zero with a nonnegative imaginary part. Derive 3.14
    # answers the first split into real and imaginary parts too, and unconditionally;
    # there the real part of the side is `3*(2*y^2 - 8*y + 25)/(2*(y^2 - 8*y + 25))`,
    # positive for every real y.
    assert sol("SQRT(x^2 + y^2) + x + #i*y = 3 + 4*#i", ("x",)) == [
        "x = 3*(25 - 8*y)/(2*(y^2 - 8*y + 25))"
        " - #i*(2*y^3 - 16*y^2 + 57*y - 100)/(2*(y^2 - 8*y + 25))"
    ]
    assert sol("SQRT(x) = 1 + #i*y", ("x",)) == ["x = -y^2 + 1 + 2*#i*y"]
    assert sol("SQRT(x) = -1 - #i*y", ("x",)) == []
    # On the imaginary axis the root is the half with a nonnegative imaginary part, so
    # the boundary belongs to the side above the real axis and not to the one below.
    assert sol("SQRT(x) = y + #i", ("x",)) == ["x = IF(y >= 0, y^2 - 1 + 2*#i*y)"]
    assert sol("SQRT(x) = y - #i", ("x",)) == ["x = IF(y > 0, y^2 - 1 - 2*#i*y)"]
    assert sol("SQRT(x) = #i*y", ("x",)) == ["x = IF(y >= 0, -y^2)"]
    assert sol("SQRT(x + y) = a + #i", ("x",)) == [
        "x = IF(a >= 0, -y + a^2 - 1 + 2*#i*a)"
    ]


def test_a_complex_side_in_several_parameters_is_guarded_by_its_parts():
    # The side is no real number to compare with zero; the condition is on its real
    # and imaginary parts.
    assert sol("SQRT(x^2 + y^2) + x + #i*y = a + 4*#i", ("x",)) == [
        "x = IF(a*(2*y^2 - 8*y + a^2 + 16)/(y^2 - 8*y + a^2 + 16) > 0 OR "
        "(y - 4)*(8*y - a^2 - 16)/(y^2 - 8*y + a^2 + 16) >= 0 AND "
        "a*(2*y^2 - 8*y + a^2 + 16)/(y^2 - 8*y + a^2 + 16) = 0, "
        "-a*(8*y - a^2 - 16)/(2*(y^2 - 8*y + a^2 + 16))"
        " - #i*(2*y^3 - 16*y^2 + y*(a^2 + 48) - 4*a^2 - 64)/(2*(y^2 - 8*y + a^2 + 16)))"
    ]


def test_a_higher_root_is_solved_where_the_side_is_principal():
    # `P^(1/n) = Q` holds where `P = Q^n` and `Q` is zero or has its argument in
    # `(-pi/n, pi/n]`. A real side is there where it isn't negative: the principal
    # cube root of -8 is `1 + SQRT(3)*#i`, not -2.
    assert sol("x^(1/3) = a", ("x",)) == ["x = IF(a >= 0, a^3)"]
    assert sol("x^(1/3) = -2", ("x",)) == []
    assert sol("x^(1/3) + y = a", ("x",)) == ["x = IF(a - y >= 0, -(y - a)^3)"]
    # A complex side is there in a sector, open below and closed above.
    assert sol("x^(1/3) = 1 + #i*y", ("x",)) == [
        "x = IF(-SQRT(3) < y <= SQRT(3), -3*y^2 + 1 + #i*(3*y - y^3))"
    ]
    assert sol("x^(1/4) = y + #i", ("x",)) == [
        "x = IF(y >= 1, y^4 - 6*y^2 + 1 + 4*#i*(y^3 - y))"
    ]
    assert sol("x^(1/3) = -1 + #i*y", ("x",)) == []
    assert sol("x^(1/3) = #i*y", ("x",)) == ["x = IF(y = 0, 0)"]


@pytest.mark.parametrize("branch", [Branch.REAL, Branch.ANY])
def test_a_higher_root_off_the_principal_branch_is_not_held_to_its_range(branch):
    # Real takes the cube root of `a^3` as `a` for a negative `a` too, and Any takes a
    # power of a power as one power.
    context = Context(branch=branch)
    assert sol("x^(1/3) = a", ("x",), context) == ["x = a^3"]
    assert sol("x^(1/3) + y = a", ("x",), context) == ["x = (a - y)^3"]
    # A square root is the principal one on every branch.
    assert sol("SQRT(x) = a", ("x",), context) == ["x = IF(a >= 0, a^2)"]


def test_two_square_roots_are_solved_where_both_sides_are_principal():
    # Squaring one root across leaves the other alone: at the candidate `(a - 9)^2/36`
    # the roots are `(9 + a)/6` and `(9 - a)/6`, and both must be nonnegative. At a =
    # -27 the candidate is 36 and the left side is 3 + 6.
    assert sol("SQRT(x + a) + SQRT(x) = 3", ("x",)) == [
        "x = IF(-9 <= a <= 9, (a - 9)^2/36)"
    ]
    assert sol("SQRT(x + a) - SQRT(x) = 1", ("x",)) == ["x = IF(a >= 1, (a - 1)^2/4)"]
    assert sol("SQRT(x + a) + SQRT(x) = -3", ("x",)) == []
    assert sol("SQRT(x + 1) + SQRT(x) = b", ("x",)) == [
        "x = IF(b >= 1, (b + 1)^2*(b - 1)^2/(4*b^2))"
    ]
    # Of the two roots of the square, one is a solution for some a and one for none.
    assert sol("2*SQRT(x + a) - 3*SQRT(x - a) = 1", ("x",)) == [
        "x = IF(a >= 1/8, -12*SQRT(10*a + 1)/25 + 13*a/5 + 13/25)"
    ]
    assert sol("SQRT(x + a) + SQRT(x) = b", ("x",)) == [
        "x = IF((a + b^2)/b >= 0 AND (a - b^2)/b <= 0, (a - b^2)^2/(4*b^2))"
    ]


def test_two_square_roots_with_a_complex_side_are_solved_by_its_parts():
    # At y = 1 the answer is `-1/2 + 3*#i/8`, whose roots are `1/4 + 3*#i/4` and `3/4 +
    # #i/4`.
    assert sol("SQRT(x + 1) + SQRT(x) = 1 + #i*y", ("x",)) == [
        "x = -y^2*(y^4 + 3*y^2 + 4 - 2*#i*(y^3 + 2*y))/(4*(y^2 + 1)^2)"
    ]
    assert sol("SQRT(x + a) + SQRT(x) = 1 + #i", ("x",)) == [
        "x = IF(-2 <= a <= 2, -a/2 + #i*(4 - a^2)/8)"
    ]
