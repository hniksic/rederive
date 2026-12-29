"""Simplify at non-exact precision.

Covers Approximate mode, the approX command and `APPROX` function, Mixed mode, and
Decimal notation. Cases are written inline, as in `test_simplify.py`, so a failure shows
the mathematics. Key rules: approX is Simplify at Approximate precision, so `pi` gives
`3.141592653` either way; `1 + APPROX(pi)` in an exact line is the rational
`412221/99532`, but a line that is just `APPROX(pi)` is approX of `pi`; whole numbers
never get decimal digits; and an approximation shows only digits that are correct for the
value.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import sympy as sp
from simplifying import declaring, parse, simp

from rederive.engine import pipeline
from rederive.engine.approximation import approximated, by_quadrature, carried
from rederive.engine.computing import Context, approx, to_sympy
from rederive.engine.context import Definition, Notation, Precision
from rederive.engine.vectors import Vector
from rederive.model.session import Session
from rederive.syntax import ParseState


# Built as a session builds them: setting the precision also sets a matching notation,
# so approximate results are shown as digits rather than ratios.
APPROXIMATE = Context().with_precision(Precision.APPROXIMATE)
MIXED = Context().with_precision(Precision.MIXED)
# Exact arithmetic shown as digits, to see the value of an approximation made inside an
# exact line.
DECIMAL = Context(notation=Notation.DECIMAL)


def test_a_single_root_of_a_polynomial_approximates_to_that_root():
    """`ROOT_OF`, one indexed root of a polynomial, approximates to a number.

    Nothing produces `ROOT_OF` today; it exists as the companion of `ROOT_SUM`, but must
    still approximate. The quintic's one real root is 1.1673039782...
    """
    assert approx(parse("ROOT_OF(t^5 - t - 1, t, 0)"), Context(), 10).text == (
        "1.167303978"
    )


def test_a_root_sum_is_numeric_once_the_free_variable_has_a_value():
    total = "ROOT_SUM(t^4 + t + 1, t, LN(x - t)/(4*t^3 + 1))"
    assert simp(f"APPROX({total})") == total
    assert simp(f"APPROX(SUBST({total}, x, 0))") == "-0.8358775918"


def test_cancellation_in_a_root_sum():
    # Two opposite imaginary logarithms cancel even at working precision.
    assert simp("APPROX(ROOT_SUM(t^2 + 1, t, LN(-t)))") == "0"
    # Both log arguments round to 1 for the first several evaluations, but
    # their product is 1 - 2*10^-200.
    assert simp("APPROX(ROOT_SUM(t^2 - 2, t, LN(1 + t/10^100)))") == (
        "-2.000000000*10^-200"
    )
    # The quartic's conjugate pairs have product 1 together. The log sum is zero,
    # but the residual from rounded roots has no reliable digits.
    total = "ROOT_SUM(t^4 + t + 1, t, LN(-t))"
    assert simp(f"APPROX({total})") in ("0", total)
    # At x = 10^5 the weighted sum is about -1/(3*x^3), below the rounding
    # error of its individual terms at the default precision with guard digits.
    assert simp("APPROX(ROOT_SUM(t^4 + t + 1, t, LN(10^5 - t)/(4*t^3 + 1)))") == (
        "-3.333333333*10^-16"
    )


def test_approximating_the_solutions_of_an_equation_keeps_their_order():
    """Each approximation stands where its exact solution does, so the two lines can be
    read side by side and `RHS` of both selects the same solutions."""
    solved = simp("SOLVE(x^3 + 15*x^2 + 111*x + 442, x)")
    assert simp(solved) == solved
    assert approx(parse(solved), Context(), 10).text == (
        "x = -8.031602853 OR x = -3.484198573 + 6.549271860*#i "
        "OR x = -3.484198573 - 6.549271860*#i"
    )
    assert approx(parse("x = pi OR x = #e OR x = 1/3"), Context(), 6).text == (
        "x = 3.14159 OR x = 2.71828 OR x = 0.333333"
    )


def test_a_special_function_typed_in_lower_case_approximates():
    assert approx(parse("erfi(1)"), Context(), 6).text == "1.65042"


# -- precision ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    # Two thirds is truncated to `0.666666`, not rounded to `0.666667`.
    [("pi", "3.141592653"), ("SQRT(3)", "1.732050807"), ("1/2 + 1/6", "0.6666666666")],
    ids=str,
)
def test_approximate_mode(text, expected):
    assert simp(text, APPROXIMATE) == expected


def test_an_ordering_with_an_undefined_side_is_undecided_in_every_precision():
    """The unknown may be any value, so an ordering with it is `?` under Approximate as
    it is exactly: a constant has no inverse, and the test stands. Derive 6.10 gives 3
    for `IF(? > 0, 1, 2, 3)` and `IF(ABS(?) >= 0, 1, 2, 3)`, and `?` for `ABS(?) >= 0`,
    under Approximate."""
    written = "IF(ABS(ITERATE(-7, x, 0, -1)) >= 0, 1, 2)"
    assert simp(written, APPROXIMATE) == written
    assert simp(written) == written
    assert simp("ABS(?) >= 0", APPROXIMATE) == "?"
    assert simp("IF(ABS(?) >= 0, 1, 2, 3)", APPROXIMATE) == "3"
    assert simp("IF(? > 0, 1, 2, 3)", APPROXIMATE) == "3"
    assert simp("IF(? = 0, 1, 2, 3)", APPROXIMATE) == "3"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A power of a negative number to a rational with a large denominator is too
        # costly to build exactly, and is approximated as its principal value.
        ("5*(-1)^(307249147/1500000000)", "4.000000000 + 2.999999999*#i"),
        ("(-3)^(1234567891/1000000000)", "-2.874679746 - 2.608632609*#i"),
    ],
    ids=str,
)
def test_a_held_power_of_a_negative_number_approximates_to_its_principal_value(
    text, expected
):
    assert simp(text, APPROXIMATE) == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("pi", "3.141592653"), ("SQRT(3)", "1.732050807")], ids=str
)
def test_approx_is_simplify_at_another_precision(text, expected):
    # The manual defines approX as Simplify with precision set to Approximate, so it
    # gives the same answers from an exact context.
    assert approx(parse(text), Context()).text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    # A simpler rational lies within tolerance just below each, and choosing it would
    # show a wrong digit.
    [
        ("3.141592653", "3.141592653"),
        ("1.732050807", "1.732050807"),
        ("0.333333", "0.333333"),
    ],
    ids=str,
)
def test_a_typed_decimal_keeps_its_digits(text, expected):
    assert simp(text, APPROXIMATE) == expected


@pytest.mark.parametrize(
    ("text", "precision", "notation", "expected"),
    [
        # Derive User Group Newsletter 22, WUNDER1.MTH.
        ("x^4 + 4.99999*x^3", 2, 6, "x^4 + 5*x^3"),
        ("x^4 + 4.99999*x^3", 2, 2, "x^4 + 5*x^3"),
        ("x^4 + 4.99999*x^3", 2, 10, "x^4 + 5*x^3"),
        ("4.99999", 3, 6, "5"),
        ("9.99999", 2, 6, "10"),
        ("365.99999", 2, 6, "366"),
        ("365.99999", 6, 6, "366"),
        ("0.12399", 3, 3, "0.124"),
        # Rounding down, the value keeps its truncated digits.
        ("4.94999", 3, 3, "4.95"),
        ("4.99999", 6, 6, "4.99999"),
    ],
    ids=str,
)
def test_a_decimal_that_rounds_up_becomes_its_rounding(
    text, precision, notation, expected
):
    """Near the next digit, the first convergent within tolerance is that digit, which
    is the value's rounding: `4.99999` to two digits is 5, not `4.995`, which has digits
    the value has at no precision, shown when NotationDigits exceeds PrecisionDigits."""
    context = replace(
        APPROXIMATE, precision_digits=precision, notation_digits=notation
    )
    assert simp(text, context) == expected


def test_approx_takes_the_digits_it_is_given():
    assert approx(parse("pi"), Context(), 12).text == "3.14159265358"


APPROXIMATED = [
    # The function inside a line, not the command: it approximates its argument and
    # leaves the rest of the line alone, in Exact mode too. The result is a rational,
    # and computing with it is exact arithmetic on that rational.
    ("1 + APPROX(pi)", "412221/99532"),
    ("1/2 + APPROX(1/3)", "5/6"),
    ("APPROX(1/2) + x", "x + 1/2"),
    ("2*APPROX(1/2)", "1"),
    ("[APPROX(1/3), 1/3]", "[1/3, 1/3]"),
    # A whole number needs no decimal digits.
    ("APPROX(2 + 3)", "5"),
    # Nothing to approximate.
    ("APPROX(x + 1)", "x + 1"),
]


@pytest.mark.parametrize(("text", "expected"), APPROXIMATED, ids=str)
def test_the_approx_function_approximates_where_it_stands(text, expected):
    assert simp(text) == expected


SHOWN_APPROXIMATIONS = [
    # The approximation itself is shown in digits wherever it stands, as Mixed notation
    # writes it: a simple ratio stays one. Read back, an answer is the rational its
    # digits write, as an approX answer is.
    ("[APPROX(1/3), APPROX(pi)]", "[1/3, 3.141592653]"),
    ("[APPROX(SQRT(2)), 1]", "[1.414213562, 1]"),
    ("[[APPROX(SQRT(2)), 1], [1, 2]]", "[[1.414213562, 1], [1, 2]]"),
    ("{APPROX(SQRT(2)), 1}", "{1, 1.414213562}"),
    ("APPROX(SQRT(2)) + x", "x + 1.414213562"),
    ("y*APPROX(SQRT(2))", "1.414213562*y"),
    ("SIN(APPROX(SQRT(2)))", "SIN(1.414213562)"),
    ("x = APPROX(SQRT(2))", "x = 1.414213562"),
    ("[APPROX(100!), 2]", "[9.332621544*10^157, 2]"),
    # Hawaii's Fig. 8.2.
    (
        "VECTOR([APPROX(1 + COS(t)), t], t, 0, pi, pi/2)",
        "[[2, 0], [1, pi/2], [0, pi]]",
    ),
    (
        "VECTOR([APPROX(1 + COS(t)), t], t, pi/4, pi, pi/2)",
        "[[1.707106781, pi/4], [0.2928932188, 3*pi/4]]",
    ),
]


@pytest.mark.parametrize(("text", "expected"), SHOWN_APPROXIMATIONS, ids=str)
def test_an_approximation_the_approx_function_makes_is_shown_in_digits(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 + APPROX(pi)", "4.141592653"),
        ("[APPROX(1/3), APPROX(pi)]", "[0.3333333333, 3.141592653]"),
        ("1/2 + APPROX(1/3)", "0.8333333333"),
    ],
    ids=str,
)
def test_what_the_approx_function_leaves_shows_its_digits(text, expected):
    # The same values as above under Decimal notation: the function decides the value,
    # the notation decides how it is written.
    assert simp(text, DECIMAL) == expected


#: `ATAN(1/2) + ATAN(1/3)` is `pi/4`, which exact comparison can't establish, so exact
#: SORT leaves this list unsorted.
_UNDECIDED = "[pi/4, 1/2, ATAN(1/2) + ATAN(1/3)]"


def test_sort_compares_approximated_elements():
    """Under Approximate, SORT sorts the approximated elements, so the order agrees with
    the values shown and is always decided. Elements equal at working precision keep
    their order. Other expressions follow the numbers and variables."""
    line = "SORT([3, y, pi, #e, SQRT(2), x, 1/3, -3])"
    assert simp(line, APPROXIMATE) == (
        "[-3, 0.3333333333, 1.414213562, 2.718281828, 3, 3.141592653, x, y]"
    )
    assert simp(f"SORT({_UNDECIDED})") == f"SORT({_UNDECIDED})"
    sorted_ = "[0.5, 0.7853981633, 0.7853981633]"
    assert simp(f"SORT({_UNDECIDED})", APPROXIMATE) == sorted_
    assert simp(f"APPROX(SORT({_UNDECIDED}))") == sorted_
    assert simp("SORT([x + 1, 2])", APPROXIMATE) == "[2, x + 1]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # An approximate number has only its precision's worth of digits, so Decimal
        # notation writes one far from 1 with a power of ten, as Scientific does,
        # rather than padding with meaningless zeros.
        ("APPROX(#e^(pi*SQRT(163)))", "2.625374126*10^17"),
        ("APPROX(EXP(100))", "2.688117141*10^43"),
        ("APPROX(EXP(-100))", "3.720075976*10^-44"),
        ("APPROX(100!)", "9.332621544*10^157"),
        ("APPROX(LN(1 + 10^(-15)))", "9.999999999*10^-16"),
        ("APPROX(SQRT(2)*10^20)", "1.414213562*10^20"),
        ("APPROX(10^(-7))", "10^-7"),
        ("APPROX(2^100)*x", "1.267650600*10^30*x"),
        # An approximate whole number with more digits than the precision is
        # shortened too.
        ("APPROX(123456789)", "1.23456789*10^8"),
        # Zeros stand for digits of the value that follow, so a value whose digits
        # end is shown without them, as Derive 6.10 writes the first and the last two.
        ("APPROX(123456789/1000)", "1.23456789*10^5"),
        ("APPROX(10^12)", "10^12"),
        ("APPROX(5/17)", "0.2941176470"),
        ("APPROX(PVAL(5%/12, 24, -200, 1000, 1))", "3672.749170"),
        # A moderate magnitude is written plainly.
        ("APPROX(1234)", "1234"),
        ("APPROX(0.000123)", "0.000123"),
        # An exact number is written out in full, however long.
        ("100!", str(math.factorial(100))),
        ("1/2^100", "0.0000000000000000000000000000007888609052"),
        ("123456789", "123456789"),
    ],
    ids=str,
)
def test_decimal_notation_writes_an_approximate_number_to_its_precision(text, expected):
    assert simp(text, DECIMAL) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("EXP(100)", "2.688117141*10^43"),
        ("2^100", "1.267650600*10^30"),
        ("x/3", "0.3333333333*x"),
    ],
    ids=str,
)
def test_decimal_notation_in_approximate_mode_writes_every_number_to_its_precision(
    text, expected
):
    context = replace(APPROXIMATE, notation=Notation.DECIMAL)
    assert simp(text, context) == expected


def test_decimal_notation_in_mixed_mode_writes_only_the_approximations_shortened():
    context = replace(MIXED, notation=Notation.DECIMAL)
    assert simp("SQRT(2)*10^20", context) == "1.414213562*10^20"
    assert simp("10^20/3", context) == "33333333333333333333.3"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("APPROX(1/2)", "0.5"),
        ("APPROX(pi)", "3.141592653"),
        ("APPROX([1/3, pi])", "[0.3333333333, 3.141592653]"),
        ("APPROX(x/3)", "0.3333333333*x"),
        ("APPROX(1/3, 3)", "0.333"),
        ("APPROX(pi, 12)", "3.14159265358"),
        # Nothing to approximate.
        ("APPROX(2 + 3)", "5"),
        ("APPROX(x + 1)", "x + 1"),
    ],
    ids=str,
)
def test_a_line_that_is_an_approx_call_is_approx_of_its_operand(text, expected):
    # This is the approX command at the call's digit count, so the answer is written
    # as approximate even in an exact line.
    assert simp(text) == expected


def test_the_approx_function_takes_the_digits_it_is_given():
    # Twelve digits of pi give a nearer rational than six digits' 355/113.
    assert simp("1 + APPROX(pi, 12)") == "7144384/1725033"
    assert simp("x + APPROX(pi, 12)", replace(Context(), notation_digits=12)) == (
        "x + 3.14159265358"
    )


def test_a_convergent_at_either_end_of_the_tolerance_is_accepted():
    # At one digit the relative tolerance is 1%. In magnitude, 1/3 is exactly
    # 99% of 100/297 and 101% of 100/303.
    assert simp("[APPROX(100/297, 1), APPROX(-100/303, 1)]") == "[1/3, -1/3]"


def test_a_digit_count_is_the_digits_of_it_that_are_whole():
    """A non-integer digit count is truncated to an integer.

    NUMBER.MTH asks `PARTS` for `LOG(1/(4*n*SQRT(3))*EXP(pi*SQRT(2*n/3)), 10) + 5`
    digits (an estimate of the answer's size, plus five), which is 5.78 for `n` = 4.
    """
    assert simp("APPROX(pi, 12.5)") == simp("APPROX(pi, 12)")
    assert simp("APPROX(pi, LN(11)/LN(2) + 9)") == simp("APPROX(pi, 12)")
    # A symbolic count leaves the call unevaluated until it becomes a number, as a sum
    # index does once the sum is expanded.
    assert simp("APPROX(pi, n)") == "APPROX(pi, n)"
    assert simp("SUM(APPROX(pi, k + 11), k, 0, 1)") == simp(
        "APPROX(pi, 11) + APPROX(pi, 12)"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Special functions sympy does not prove finite, which are finite.
        ("APPROX(EI(LN(2)), 15)", "1.04516378011749"),
        ("APPROX(SI(2), 15)", "1.60541297680269"),
        ("APPROX(EI(2), 15)", "4.95423435600189"),
        ("APPROX(COSH_INT(2), 15)", "2.45266692264691"),
        # What has no exact answer still has digits, matching the original's split
        # between Simplify and approX.
        ("APPROX(INT(SIN(x)/x, x, 1, 2), 15)", "0.659329906435511"),
        ("APPROX(SUM(1/(k^3 + 1), k, 1, inf), 15)", "0.686503342338623"),
        # Only an infinity has no digits.
        ("APPROX(LN(0), 15)", "-inf"),
        ("APPROX(1/0, 15)", "±inf"),
    ],
    ids=str,
)
def test_a_value_sympy_leaves_open_is_approximated_rather_than_refused(text, expected):
    """Only values known to be infinite are refused; unknown finiteness is not.

    Sympy's `is_finite` is `None` for `SI`, `EI`, and any integral or sum it can't
    evaluate, so requiring proven finiteness would leave them all unapproximated.

    Decimal notation shows ten digits, not the fifteen the approximation was made to.
    """
    assert simp(text, DECIMAL) == expected


def test_an_approximation_holds_the_digits_it_was_asked_for():
    # The rational behind the digits above, kept as a rational inside a line: more
    # requested digits give a nearer rational, regardless of how many get printed.
    assert simp("1 + APPROX(EI(LN(2)), 6)") == "5117/2502"
    assert simp("1 + APPROX(EI(LN(2)), 15)") == "157134723/76832342"
    # Shown, it has only the digits it was made to, and no more than the notation's.
    assert simp("y + APPROX(EI(LN(2)), 6)") == "y + 1.04516"
    assert simp("y + APPROX(EI(LN(2)), 15)") == "y + 1.045163780"


def test_approx_waits_for_the_value_it_is_asked_to_approximate():
    """`APPROX` is held back until its argument is evaluated, not rounded on conversion.

    The integral is evaluated first and `APPROX` sees the result, here a logarithm, so
    an answer approximated from anything else would visibly differ.
    """
    assert simp("1 + APPROX(INT(1/x, x, 1, 2))") == "639351/377611"
    assert simp("INT(1/x, x, 1, 2)") == "LN(2)"


def test_a_number_that_needs_no_digits_does_not_get_any():
    # Derive's approximate numbers are rationals accurate to the precision, and an
    # integer approximates to itself.
    assert simp("2 + 3", APPROXIMATE) == "5"
    assert simp("2*y*3", APPROXIMATE) == "6*y"
    assert simp("SQRT(4)", APPROXIMATE) == "2"


def test_exact_mode_reads_a_decimal_as_the_fraction_it_is():
    assert simp("0.1") == "1/10"
    assert simp("2.5*2") == "5"


def test_mixed_mode_approximates_the_irrational_and_keeps_the_rational_exact():
    assert simp("SQRT(3)", MIXED) == "1.732050807"
    # Truncated, not rounded: the sum is 3.47492598692..., whose ten digits are
    # 3.474925986.
    assert simp("1/3 + pi", MIXED) == "3.474925986"
    # The manual's example: the difference of the fractions is exact, so its root is
    # exactly 2/3. Approximate mode rounds them first and loses that.
    exercise = "SQRT(3422357/2313 - 1140443/771)"
    assert simp(exercise, MIXED) == "2/3"
    assert simp(exercise, APPROXIMATE) != "2/3"


#: Non-real numbers are approximated part by part, real and imaginary. The answers are
#: the original's.
COMPLEX_APPROXIMATED = [
    ("SQRT(-2)", "1.414213562*#i"),
    ("(-8)^(1/3)", "1 + 1.732050807*#i"),
    ("LN(-1)", "3.141592653*#i"),
    ("(SQRT(3) + #i)^5", "-27.71281292 + 16*#i"),
    ("(SQRT(2) + #i)^3", "-1.414213562 + 5*#i"),
]


@pytest.mark.parametrize(("text", "expected"), COMPLEX_APPROXIMATED, ids=str)
@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=["approximate", "mixed"])
def test_a_complex_number_is_approximated_part_by_part(text, expected, context):
    assert simp(text, context) == expected


def test_a_function_of_a_function_value_gets_the_digits_it_needs():
    # `TAN(11 + 30*#i)` is within `10^-26` of the arctangent's pole at `#i`.
    assert simp("ATAN(TAN(11 + 30*#i))", APPROXIMATE) == "-1.566370614 + 30*#i"


def test_an_approximated_solution_stays_a_relation():
    # `x` is real, but a complex root is a solution soLve found, not `false`.
    answer = simp("SOLVE(x^6 + x^5 + x^4 + x^3 + x^2 + x + 1 = 0, x)", APPROXIMATE)
    assert answer.count("x = ") == 6
    assert answer.count(" OR ") == 5


#: A root of `x^1000 = 12`, written in radicals the way soLve writes it.
ROOT_OF_TWELVE = (
    "12^(1/1000)*(SQRT(2)*SQRT(5/8 - SQRT(5)/8)/2 + SQRT(10)/8 + SQRT(2)/8"
    " - SQRT(10)*#i/8 + SQRT(2)*#i*SQRT(5/8 - SQRT(5)/8)/2 - SQRT(2)*#i/8)"
)

#: Every digit shown must be correct: a value is computed as if exactly and rounded only
#: at the end. Rounding the pieces first would carry their error into the result (the
#: thousandth power of the root of twelve came out `11.9994 + 0.000252822*#i` that way,
#: and the original gives `12 - 0.000430980*#i`), and cancellation between rounded
#: pieces could wipe out the value entirely.
EXACT_DIGITS = [
    (f"({ROOT_OF_TWELVE})^1000", "12"),
    ("SQRT(10^200 + 1) - 10^100", "5.000000000*10^-101"),
    ("x + SQRT(1000003) - SQRT(1000002)", "x + 0.0004999993750"),
    # Zero, though unproven: no nonzero value is that small relative to its parts.
    ("SQRT(2) + SQRT(3) - SQRT(5 + 2*SQRT(6))", "0"),
    # An imaginary part much smaller than the real part keeps its own digits.
    ("(SQRT(2) + #i/10^8)^2 - 2", "-1.000000000*10^-16 + 2.828427124*10^-8*#i"),
    # So does one below the precision of the real part, where it is a part of the
    # value rather than noise.
    ("EXP(#i/10^30)", "1 + 1.000000000*10^-30*#i"),
    # The rest go wrong if intermediate values are rounded to working precision.
    # A huge argument reduced by a rounded pi loses the sine entirely.
    ("SIN(10^20)", "-0.6452512852"),
    ("SIN(10^100)", "-0.3723761236"),
    ("COS(10^10)", "0.8731196226"),
    # Ramanujan's near-integer, whose exponent must be known to many more digits
    # than the result shows.
    ("#e^(pi*SQRT(163))", "2.625374126*10^17"),
    # The 1 would swallow the 10^-15 before the logarithm is taken. The value is
    # 9.9999999999999995*10^-16, evaluated to fifteen digits as 9.99999999999999*10^-16,
    # whose first convergent within tolerance, 1/(10^15 + 1), shows it truncated. From
    # more digits it would be 1/(10^15 - 9999), shown as `1.000000000*10^-15`.
    ("LN(1 + 10^(-15))", "9.999999999*10^-16"),
    # So next to 1 at any distance, whether the digits of the argument cancel or not, and
    # next to the rest of the unit circle, where the real part is as small.
    ("LN(1 + 10^(-25))", "1.000000000*10^-25"),
    ("LN(1 - 10^(-1000))", "-1.000000000*10^-1000"),
    ("10^25*LN(1 + 10^(-25))", "1"),
    ("LN(1 + 10^(-25)) + LN(1 + 10^(-26))", "1.100000000*10^-25"),
    ("y + LN(2)*LN(1 + 10^(-25))", "y + 6.931471805*10^-26"),
    ("LOG(1 + 10^(-25), 1 + 10^(-27))", "100"),
    ("LN(1 + SQRT(2)*10^(-300))", "1.414213562*10^-300"),
    ("LN(SIN(1)^2 + COS(1)^2 + 10^(-30))", "1.000000000*10^-30"),
    ("LN(SQRT(2) + SQRT(3) - SQRT(5 + 2*SQRT(6)) + 1)", "0"),
    ("LN(-1 - 10^(-25))", "1.000000000*10^-25 + 3.141592653*#i"),
    ("LN(#i*(1 + 10^(-25)))", "1.000000000*10^-25 + 1.570796326*#i"),
    # The inverse functions are written by such logarithms, or lose digits likewise.
    ("ASINH(10^(-25))", "1.000000000*10^-25"),
    ("ACOTH(10^25)", "1.000000000*10^-25"),
    ("ACOSH(1 + 10^(-25))", "4.472135955*10^-13"),
    ("ACOS(1 - 10^(-25))", "4.472135955*10^-13"),
    ("ATANH(1 - 10^(-25))", "29.12888725"),
    # Both powers would overflow before they are divided.
    ("2^(10^20)/2^(10^20)", "1"),
    # Powers too big to compute exactly, of a base working precision would round to 1:
    # the base gets as many extra digits as the exponent has.
    ("(1 + 10^(-20))^(10^20)", "2.718281828"),
    ("(1 + 10^(-10))^(10^10)", "2.718281828"),
    ("(1 - 10^(-20))^(10^20)", "0.3678794411"),
    ("(1 + 10^(-20))^(2*10^20)", "7.389056098"),
    ("(-1 - 10^(-20))^(10^20 + 1)", "-2.718281828"),
    # Catastrophic cancellation.
    ("SQRT(10001) - 100", "0.004999875006"),
    # The quadrature error must stay below the last digit shown.
    ("INT(SQRT(1 - x^4), x, 0, 1)", "0.8740191847"),
]


@pytest.mark.parametrize(("text", "expected"), EXACT_DIGITS, ids=str)
@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=["approximate", "mixed"])
def test_an_approximation_shows_only_digits_of_the_value(text, expected, context):
    assert simp(text, context) == expected


@pytest.mark.parametrize("digits", [2, 15, 60])
@pytest.mark.parametrize("power", [5, 16, 17, 60, 300, 1000])
def test_a_function_is_right_next_to_the_point_where_it_loses_digits(digits, power):
    """Sympy's own evaluation, which signs and comparisons go through as well as
    approximation, is right to the digits asked for, 2 for a sign, at any distance."""
    tiny = sp.Rational(1, 10**power)
    unit = sp.Rational(3, 5) + sp.Rational(4, 5) * sp.I
    values = {
        sp.log(1 + tiny): tiny - tiny**2 / 2,
        sp.log(1 - tiny): -tiny - tiny**2 / 2,
        sp.log(-1 - tiny): tiny - tiny**2 / 2 + sp.pi * sp.I,
        sp.log(1 + sp.sqrt(2) * tiny): sp.sqrt(2) * tiny - tiny**2,
        sp.acosh(1 + tiny): sp.sqrt(2 * tiny) * (1 - tiny / 12),
        sp.acos(1 - tiny): sp.sqrt(2 * tiny) * (1 + tiny / 12),
    }
    if power <= 60:
        # `|z|^2` is `1 + 6*t/5 + t^2` at `z = (3 + 4*#i)/5 + t`.
        values[sp.re(sp.log(unit + tiny, evaluate=False))] = (
            3 * tiny / 5 + 7 * tiny**2 / 50
        )
    for value, series in values.items():
        error = abs(value.evalf(digits) - series.evalf(digits))
        assert error <= abs(series) * (10 * tiny**2 + sp.Rational(10, 10**digits)), value
    # Beside a variable sympy evaluates the function another way.
    y = sp.Symbol("y")
    beside = (y + sp.log(1 + tiny)).evalf(digits).subs(y, 0)
    assert abs(beside - tiny) <= tiny * (tiny + sp.Rational(10, 10**digits))


def test_a_logarithm_not_told_from_zero_has_no_digits():
    """A logarithm of a number that may be 1 is not found to be 0, nor to have a sign,
    by evaluating it, and a product of it doesn't claim digits."""
    one = sp.sqrt(2) + sp.sqrt(3) - sp.sqrt(5 + 2 * sp.sqrt(6)) + 1
    beyond = sp.log(sp.sin(1) ** 2 + sp.cos(1) ** 2 + sp.Rational(1, 10**200))
    for value in (sp.log(one), sp.pi * sp.log(one), beyond):
        assert value.evalf(2)._prec == 1
        assert value.evalf(15)._prec == 1
    assert beyond.evalf(5, maxn=300)._prec > 1


def test_a_function_of_a_number_not_told_from_a_pole_is_not_found():
    """The value is infinite if the argument is the pole, and any number if it isn't."""
    hidden = sp.sqrt(2) + sp.sqrt(3) - sp.sqrt(5 + 2 * sp.sqrt(6))
    logarithms = sp.log(2) + sp.log(3) - sp.log(6)
    for zero in (hidden, logarithms):
        for value in (sp.atanh(1 + zero), sp.acoth(1 + zero), sp.log(zero)):
            for digits in range(1, 40):
                assert not value.evalf(digits).has(sp.Float), (value, digits)


def test_a_function_of_a_number_not_told_from_zero_claims_the_digits_it_has():
    zero = sp.sin(1) * sp.cos(2) + sp.cos(1) * sp.sin(2) - sp.sin(3)
    for function in (sp.asin, sp.atan, sp.atanh, sp.asinh):
        assert function(zero).evalf(15)._prec == 1
    # At 0 and 1 these have a value of their own, which a small error hardly changes.
    half_pi = sp.pi.evalf(15) / 2
    y = sp.Symbol("y")
    assert sp.acos(zero).evalf(15) == half_pi
    assert abs((y + sp.asin(1 + zero)).evalf(15).subs(y, 0) - half_pi) < 1e-14


@pytest.mark.parametrize(
    "step",
    [
        lambda a: sp.log(1 + a),
        lambda a: sp.log(1 + sp.erf(a)),
        lambda a: sp.atanh(a),
        lambda a: sp.acosh(1 + a),
    ],
    ids=["log", "erf", "atanh", "acosh"],
)
@pytest.mark.parametrize("start", [sp.Rational(1, 30), sp.Rational(1, 10**30)], ids=str)
def test_nested_functions_are_not_evaluated_anew_for_each_one_outside(step, start):
    """Evaluated twice by each function around it, the innermost of these would be
    evaluated `2^25` times, for hours."""
    value = start
    for _ in range(25):
        value = step(value)
    evaluated = value.evalf(15)
    assert evaluated._prec > 1 and evaluated > 0


#: A real integrand that rounding takes below a branch cut, as `SIN(t)^(2/3)` near `t =
#: pi`, gives quadrature an imaginary part of noise, about `10^-44` here, which must not
#: show, however the value is approximated. A genuine one, however small, must.
INTEGRALS_BY_QUADRATURE = [
    ("APPROX(INT(SIN(t)^(2/3), t, 0, pi))", "2.240502600"),
    ("APPROX(INT(SIN(t)^(2/3), t, 0, pi), 15)", "2.24050260066656"),
    # The iterate is carried at working precision, five digits past the ten shown.
    ("APPROX(ITERATE(w + INT(SIN(t)^(2/3), t, 0, pi), w, 0, 1))", "2.240502600"),
    # The imaginary part is `2*COS(1)*10^-30/3`.
    (
        "APPROX(INT(SQRT(t)*COS(COS(t)), t, -10^-20, 1))",
        "0.4615333374 + 3.602015372*10^-31*#i",
    ),
    ("APPROX(1 + 10^-30*#i)", "1 + 1.000000000*10^-30*#i"),
]


@pytest.mark.parametrize(("text", "expected"), INTEGRALS_BY_QUADRATURE, ids=str)
def test_quadrature_noise_is_no_imaginary_part(text, expected):
    assert simp(text) == expected


def test_a_power_near_one_to_a_high_exponent_keeps_its_digits():
    """Rounded to working precision, `1 + 10^-5` is 1, and so is its power; computed
    exactly, it is close to `#e`. Only Approximate mode is checked, since Mixed keeps
    the half-million-digit exact rational until it is written."""
    assert simp("(1 + 10^(-5))^(10^5)", APPROXIMATE) == "2.718268237"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A root of a long rational is not factored, but its digits within the step
        # are all there: the difference cancels sixteen of them.
        (
            "SQRT(100000000000000000000000000000001) - 10000000000000000",
            "5.000000000*10^-17",
        ),
        ("SQRT(1234567890123456789/987654321987)", "1118.033983"),
        ("SQRT(1234567890123456789^2/987654321987^2)", "1.249999987*10^6"),
        ("(1234567890123456789/987654321987)^(3/2) - 1", "1.397542463*10^9"),
        (
            "ABS([1234567890123456789/987654321987, 2345678901234567/3456789])",
            "6.785727682*10^8",
        ),
        (
            "ABS(1234567890123456789/987654321987 + 2345678901234567/3456789*#i)",
            "6.785727682*10^8",
        ),
        ("ABS(3 + 4*#i)", "5"),
    ],
)
def test_a_root_of_a_long_rational_keeps_every_digit(text, expected):
    assert simp(text, APPROXIMATE) == expected


def test_a_power_too_big_to_approximate_stands():
    # Approximated, `10^10^10` would be a ten-billion-digit rational, no more writable
    # than the exact power.
    assert simp("10^10^10", APPROXIMATE) == "10^(10^10)"


def test_a_long_exact_answer_is_written_out_quickly():
    # (1 + 1/n)^n for n = 10000 has over 40000 digits on each side of the bar.
    written = simp("(1 + 10^(-4))^(10^4)")
    numerator, denominator = written.split("/")
    assert denominator == "1" + "0" * 40000
    assert numerator.startswith("27181459268")


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=["approximate", "mixed"])
def test_an_approximation_is_read_from_its_decimal_digits(context):
    """An approximation comes from a float's decimal digits, not its binary value.

    `SQRT(10^200 + 1)` evaluates to a float that prints as `1.0000000000e+100` but is
    stored as `10^100 - 1.73*10^87`. The printed digits are what count.
    """
    assert simp("SQRT(10^200 + 1)", context) == "10^100"


def test_numerals_come_back_in_the_input_base():
    state = ParseState(input_base=16)
    assert simp("0FF + 1", Context(input_base=16), state) == "100"


# -- values carried from step to step -----------------------------------------


def defining(context, **definitions):
    """`context` with functions defined, each given as `(parameters, body)`."""
    state = declaring(*definitions)
    functions = {
        name: Definition(tuple(parameters.split(",")), parse(body, state))
        for name, (parameters, body) in definitions.items()
    }
    return replace(context, functions={**context.functions, **functions})


def test_every_number_in_a_matrix_is_approximated():
    assert simp("[[SQRT(2), 1], [pi, 1/3]]", APPROXIMATE) == (
        "[[1.414213562, 1], [3.141592653, 0.3333333333]]"
    )


def test_the_numbers_of_a_carried_vector_are_rounded():
    # A program's vector of numbers is rounded as it is stored, as a number is: a
    # Gauss-Newton fit stores its parameters and the inverse of a matrix product each
    # step, and kept exact their digits grew into the thousands.
    huge, x = sp.Rational(3**500, 7**300), sp.Symbol("x")
    vector = Vector(Vector(huge, sp.Rational(1, 3)), Vector(x, sp.Integer(5)))
    rounded = carried(vector, Context().with_precision(Precision.APPROXIMATE))
    (first, third), (variable, five) = (row.args for row in rounded.args)
    assert first == carried(huge, Context().with_precision(Precision.APPROXIMATE))
    assert first.q < 10**20 and third.q < 10**20
    assert (variable, five) == (x, 5)


def test_a_system_iterates_numerically_in_approximate_mode():
    # Newton's method on the first component; left exact, each iterate nests the last
    # one inside its sine and cosine.
    text = "ITERATES([x - (x - COS(x))/(1 + SIN(x)), y], [x, y], [1, 0], 3)"
    assert simp(text, APPROXIMATE) == (
        "[[1, 0], [0.7503638678, 0], [0.7391128909, 0], [0.7390851333, 0]]"
    )


def test_a_vector_of_numbers_iterates_without_being_simplified(monkeypatch):
    # A numeric system stepped a thousand times: simplifying each iterate, a vector of
    # numbers it rounds as they are, took ten times as long as the arithmetic.
    simplified = []
    argument = pipeline._argument

    def recording(value, *args, **kwargs):
        simplified.append(value)
        return argument(value, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_argument", recording)
    text = "ITERATE([x + 0.01, y + 0.01*SIN(x*y)], [x, y], [0, 1], 20)"
    assert simp(text, APPROXIMATE) == "[0.2, 1.019106463]"
    assert not any(isinstance(value, Vector) for value in simplified)


def test_an_iteration_without_a_count_runs_until_it_repeats():
    # SOLVE.MTH's `NEWTON(u, x, x0, n)` called without `n` runs to convergence;
    # exactly, Newton's method for SQRT(3) never repeats.
    text = "ITERATES((x^2 + 3)/(2*x), x, 2)"
    assert simp(text, APPROXIMATE) == (
        "[2, 1.75, 1.732142857, 1.732050810, 1.732050807, 1.732050807]"
    )


def test_an_iteration_settling_on_a_rounding_boundary_has_converged():
    # At four digits the iterates end `0.7181, 0.7182, 0.7181`; the steps between them
    # shrink, so this is the limit seen through rounding, not a cycle.
    four = Context().with_precision(Precision.APPROXIMATE, 4)
    assert simp("ITERATE(-0.5*SIN(t) + pi/3, t, pi/3)", four) == "0.7181"
    assert simp("ITERATE(1/x, x, 1.0001)", four) == "?"


def test_a_test_between_numbers_is_decided_on_their_approximations():
    # Muller's method picks the root of larger magnitude: decided exactly, the complex
    # radicals took seconds a step.
    text = (
        "IF(ABS(27/2 + SQRT(2993/16 - 22*#i)) >= ABS(27/2 - SQRT(2993/16 - 22*#i)),"
        " 1, 2)"
    )
    assert simp(text, APPROXIMATE) == "1"


def test_a_recursion_goes_numeric_step_by_step():
    # The arithmetic-geometric mean of 1 and 2 is 1.4567910310...; computed exactly,
    # each level nests the square roots of the last.
    context = defining(
        APPROXIMATE, AGM=("a,b,n", "IF(n = 0, a, AGM((a + b)/2, SQRT(a*b), n - 1))")
    )
    assert simp("AGM(1, 2, 8)", context) == "1.456791031"


def test_a_function_computes_its_own_value_exactly():
    # Only the value a call returns is rounded, so the cancellation inside the body
    # keeps its digits: the value is 0.0049998750...
    context = defining(APPROXIMATE, F=("x", "SQRT(x) - 100"))
    assert simp("F(10001)", context) == "0.004999875006"


def test_a_value_with_a_variable_is_carried_exactly():
    context = defining(APPROXIMATE, F=("x", "x/3 + SQRT(2)"))
    assert simp("3*F(y)", context) == "y + 4.242640687"


@pytest.mark.parametrize("context", [APPROXIMATE, MIXED], ids=["approximate", "mixed"])
@pytest.mark.parametrize(
    "text",
    [
        "PROG(q := SOLUTIONS(s^2 - 2, s), LIM((s - q SUB 2)/(s^2 - 2), s, q SUB 2))",
        "PROG(q := SQRT(2), LIM((s - q)/(s^2 - 2), s, q))",
        "LIM((s - R(s^2 - 2) SUB 2)/(s^2 - 2), s, R(s^2 - 2) SUB 2)",
    ],
    ids=str,
)
def test_a_root_a_program_stores_stays_a_root(text, context):
    """A number whose exact form is short is carried exactly, so a limit at a root of
    the denominator, stored in a local or returned by a function, is the limit there,
    `SQRT(2)/4`. Rounded before the limit, the root would not make the denominator
    vanish, and the limit would be 0."""
    context = defining(context, R=("p", "SOLUTIONS(p, s)"))
    assert simp(text, context) == "0.3535533905"


def test_a_program_stores_an_exact_value_with_a_variable_exactly():
    # Simplified as a command at the same precision would be, the coefficient would be
    # rounded first and the limit taken where the denominator does not vanish.
    text = "PROG(q := SQRT(2)*x, LIM((s - q)/(s^2 - 2*x^2), s, q))"
    assert simp(text, APPROXIMATE) == "0.3535533905/x"


def test_a_long_sum_is_totalled_numerically():
    # The harmonic number H(100) is 5.1873775176...
    assert simp("SUM(1/k, k, 1, 100)", APPROXIMATE) == "5.187377517"


def test_an_iteration_inside_approx_goes_numeric_in_an_exact_line():
    # The same mean by ITERATE on a pair. Inside APPROX it is carried numerically,
    # where an exact line would build a tower of radicals.
    text = "1 + APPROX(ITERATE([(a + b)/2, SQRT(a*b)], [a, b], [1, 2], 8) SUB 1)"
    assert simp(text, DECIMAL) == "2.456791031"


def test_fitted_data_is_approximated_before_solving():
    # The least squares line through (0.1, TAN(0.1)) ... (0.4, TAN(0.4)).
    data = "VECTOR([x, TAN(x)], x, 0.1, 0.4, 0.1)"
    assert simp(f"FIT([x, a*x + b], {data})", APPROXIMATE) == (
        "1.074001854*x - 0.009706919529"
    )


def test_a_fit_is_approximated_as_its_model_is():
    # Derive User Group Newsletter 64, traffic.dfw: `SIN(pi/3*(t - 16.5))` is
    # `COS(pi*t/3)`, in the fit as in the model with symbolic coefficients.
    model = (
        "a*SIN(pi/12*(t - 16.5)) + b*SIN(pi/12*(t - 8.5)) + d*SIN(pi/6*(t - 16.5))"
        " + f*SIN(pi/3*(t - 8.5)) + g*SIN(pi/3*(t - 16.5)) + e*SIN(pi/6*(t - 8.5)) + c"
    )
    assert simp(f"FIT([t, {model}], VECTOR([i, i^2], i, 0, 24))", APPROXIMATE) == (
        "29.17481610*COS(1.047197551*t) + 209.0857058*SIN(0.2617993878*t - 4.319689898)"
        " + 168.0206041*SIN(0.2617993878*t - 2.225294796)"
        " + 95.08895904*SIN(0.5235987756*t - 8.639379797)"
        " + 86.28102160*SIN(0.5235987756*t - 4.450589592)"
        " + 48*SIN(1.047197551*t - 8.901179185) + 192.7540747"
    )


def test_a_fit_to_approximate_data_has_coefficients_at_their_own_scale():
    # FIT_.DMO's weighted linearization of a rational fit; numpy's least squares gives
    # 0.675509, -1.365447, -0.003606 and 1.444968. Solved exactly, the coefficients
    # are ratios of integers hundreds of digits long, shown as `1.42469*10^-230*w*(...)`.
    data = (
        "VECTOR([t, TAN(t), 1/ABS(t - 1.56725), t*TAN(t)/ABS(t - 1.56725)], t, 0, 1, 0.1)"
    )
    assert simp(f"FIT([x, y, w, w*(a*x^2 + b*x + c - d*y)], {data})", APPROXIMATE) == (
        "w*(0.6755088280*x^2 - 1.365447228*x + 1.444967922*y - 0.003605910238)"
    )


#: FIT_.MTH's rational fit: the numerator minus `y` times the denominator is fitted to
#: zero, and the fitted function is that solved for `y`.
_RATIONAL = ("f", "LIM(f, y, 0)/(-DIF(f, y))")
_LINEARIZED = "FIT([x, y, a*x^2 + b*x + c - d*y - x*y], VECTOR([t, TAN(t), 0], t, 0, {}, 0.1))"


def test_a_rational_fit_is_written_with_its_fitted_coefficients():
    # numpy: 0.907135, -0.897811, -0.0000577 and -0.906611 (the digits here are cut,
    # not rounded). The denominator is the template's `x + d`, as NUMERATOR and
    # DENOMINATOR, which FIT_ reweights with, also give it.
    context = defining(APPROXIMATE, G=_RATIONAL)
    fitted = f"G({_LINEARIZED.format(0.5)})"
    assert simp(fitted, context) == (
        "(0.9071346548*x^2 - 0.8978113610*x - 5.768141267*10^-5)/(x - 0.9066108799)"
    )
    assert simp(f"DENOMINATOR({fitted})", context) == "x - 0.9066108799"
    assert simp(f"NUMERATOR({fitted})", context) == (
        "0.9071346548*x^2 - 0.8978113610*x - 5.768141267*10^-5"
    )


def test_a_reweighted_rational_fit_stays_numeric():
    # FIT_'s one default iteration on FIT_.DMO's sixteen points, reweighted by the
    # reciprocal of the first fit's denominator. numpy: 0.452405, -1.313302, -0.029738
    # and -1.569618. With the fit solved exactly, this took minutes.
    weighted = (
        "G(FIT([x, y, w, w*(a*x^2 + b*x + c - d*y - x*y)], "
        "VECTOR([t, TAN(t), ABS(LIM(1/DENOMINATOR(u), x, t)), 0], t, 0, 1.5, 0.1)))"
    )
    context = defining(APPROXIMATE, G=_RATIONAL, H=("u", weighted))
    first = f"G({_LINEARIZED.format(1.5)})"
    assert simp(f"ITERATE(H(u), u, {first}, 1)", context) == (
        "(0.4524053719*x^2 - 1.313302296*x - 0.02973761600)/(x - 1.569618076)"
    )


#: APPROX.MTH's Pade approximant, which FIT_.DMO plots beside its fits.
_PADE = {
    "CF": ("a,m,n", "VECTOR(VECTOR(a SUB (m-n+i+j),j,1,n+1),i,1,n)"),
    "DV": ("a,m,n", "ELEMENT(ROW_REDUCE(CF(a,m,n))`,n+1)"),
    "NV": (
        "a,u,m,n",
        "VECTOR(a SUB (k+1)-SUM(u SUB (n+1-i)*a SUB (k+1-i),i,1,k),k,1,MIN(m,n))",
    ),
    "P3": (
        "a,v,u,x,c,m,n",
        "(a SUB 1+SUM(v SUB k*(x-c)^k,k,1,m))/(1-SUM(u SUB (n+1-k)*(x-c)^k,k,1,n))",
    ),
    "P2": ("a,u,x,c,m,n", "P3(a,NV(a,u,m,n),u,x,c,m,n)"),
    "P1": ("a,x,c,m,n", "P2(a,DV(a,m,n),x,c,m,n)"),
    "PADE": ("y,x,p,n,d", "P1(VECTOR(LIM(DIF(y,x,m_),x,p)/m_!,m_,0,n+d+1),x,p,n,d)"),
}


def test_an_approximate_rational_function_is_written_at_the_scale_of_its_value():
    # The coefficients carried between PADE's functions are long ratios. Cleared out
    # of the denominator, as the normal form does, they showed as `6.27810*10^-12*
    # (-1.44677*10^42*x^2 + ...)/(-5.83213*10^30*x^2 + ...)`. At x = 1 the value is
    # TAN(1), 1.55740.
    context = defining(APPROXIMATE, **_PADE)
    pade = "PADE(TAN(x), x, 1, 2, 2)"
    assert simp(pade, context) == (
        "(1.557407724*x^2 - 6.114815449*x - 0.1148154493)"
        "/(x^2 + 2.672223173*x - 6.672223173)"
    )
    # The coefficient of x is 3*TAN(1) - 2, 2.67222317396..., shown truncated here as
    # above.
    assert simp(f"DENOMINATOR({pade})", context) == "x^2 + 2.672223173*x - 6.672223173"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Ratios of short integers keep the normal form, as in CURV_FIT.DOC.
        ("3655.76/(9783*t - 11564)", "3655.76/(9783*t - 1.1564*10^4)"),
        # So does a single long number.
        ("1/(123456789012345*x + 1)", "1/(1.234567890*10^14*x + 1)"),
    ],
)
def test_an_approximate_quotient_of_short_numbers_keeps_the_normal_form(text, expected):
    assert simp(text, APPROXIMATE) == expected


def test_solve_searches_numerically_in_approximate_mode():
    # As in Mixed mode, an equation with no closed form is searched for a root.
    assert simp("SOLVE(ERF(x) + x = 1, x)", APPROXIMATE) == "x = 0.4891163449"


def test_solve_inside_approx_searches_numerically():
    text = "1 + APPROX(RHS(SOLVE(ERF(x) + x = 1, x)))"
    assert simp(text, DECIMAL) == "1.489116344"


def test_an_integral_over_an_infinite_range_of_a_vanishing_integrand():
    # BESSEL.MTH's integral for BESSEL_K(1, 1.3), which is 0.3725474956... Quadrature
    # samples the integrand so far out that `#e^-x` there can't be computed. The
    # first convergent within tolerance is 186938/501783, shown as 0.3725474956.
    t = sp.Symbol("t")
    integral = sp.Integral(
        sp.exp(-sp.Rational(13, 10) * sp.cosh(t)) * sp.cosh(t), (t, 0, sp.oo)
    )
    assert approximated(integral, APPROXIMATE) == sp.Rational(186938, 501783)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Derive approximates the logarithms in CURV_FIT's G_1 separately.
        # Collecting LN(5/2) exactly first gives a single power of 5/2.
        ("#e^(t*(LN(5) - LN(2))/3)", "2.5^(0.3333333333*t)"),
        ("5^(t/3)", "5^(0.3333333333*t)"),
        ("2^x*3^y", "2^x*3^y"),
        # The constant part of an exponent is a factor: CURV_FIT.DOC's exponential fit
        # is `3.17338*#e^(-0.701797*t)`.
        ("#e^(x + 1)", "2.718281828*#e^x"),
        ("#e^2*#e^(-t)", "7.389056098*#e^(-t)"),
    ],
)
def test_an_approximated_exponential_has_a_numeric_exponent_and_coefficient(
    text, expected
):
    assert simp(text, APPROXIMATE) == expected


def test_curv_fit_s_exponential_and_power_fits_come_out_as_documented():
    """CURV_FIT.DOC fits `3.17338 #e^(-0.701797 t)` and `2.19899/t^(1.90553)` to the
    logarithms of its data; the exact fit of the logarithms is quick too."""
    data = "[[1, 1.5], [2, 0.8], [3, 0.4], [4, 0.2], [5, 0.09], [6, 0.047]]"
    logs = f"VECTOR([{data} SUB k SUB 1, LN({data} SUB k SUB 2)], k, 1, 6)"
    both = f"VECTOR([LN({data} SUB k SUB 1), LN({data} SUB k SUB 2)], k, 1, 6)"
    line = f"FIT([x, a*x + b], {logs})"
    slope = f"(LIM({line}, x, 1) - LIM({line}, x, 0))"
    fitted = f"#e^LIM({line}, x, 0)*#e^(t*{slope})"
    assert simp(fitted, APPROXIMATE) == "3.173383384*#e^(-0.7017976365*t)"
    line = f"FIT([x, a*x + b], {both})"
    slope = f"(LIM({line}, x, 1) - LIM({line}, x, 0))"
    fitted = f"#e^LIM({line}, x, 0)*t^{slope}"
    assert simp(fitted, APPROXIMATE) == "2.198996223/t^(1.905530878)"
    assert "x" in simp(f"FIT([x, a*x + b], {logs})")


@pytest.mark.parametrize(
    "text, expected",
    [
        # BESSEL.MTH's `BESSEL_I(1, 1.3)` times pi: I_1(1.3) is 0.7973293149... There is
        # no closed form, and heuristic Risch would search for a minute before
        # quadrature; it is skipped for an integral that is going to be approximated.
        ("INT(#e^(1.3*COS(t))*COS(t), t, 0, pi)", "2.504883918"),
        # A pole inside the range is still found.
        ("INT(1/x^2, x, -1, 1)", "inf"),
        # ZETA.MTH's `DILOG(-1)`, which is Li2(2) = pi^2/4 - pi*LN(2)*#i: the range is cut
        # at the logarithm's branch point, where sympy's quadrature never settles.
        ("INT(LN(t)/(1 - t), t, 1, -1)", "2.467401100 - 2.177586090*#i"),
        # `DILOG(2)`, Li2(-1) = -pi^2/12.
        ("INT(LN(t)/(1 - t), t, 1, 2)", "-0.8224670334"),
        # HYPERGEO.MTH's `KUMMER` integrand, on which sympy's definite integration
        # searches for minutes, and FUN.MTH's `JN(2/3, 2)`, with no closed form.
        ("INT(t^2*(#e^(2*t)*(1 - t)^(-2.5) - 1), t, 0, 1/2)", "0.2957644458"),
        ("INT((1 - a^2)^(1/6)*COS(2*a), a, 0, 1)", "0.4579236772"),
        # Oscillating to infinity, integrated a half period at a time: absolutely
        # convergent, where tanh-sinh quadrature misses the digits, and convergent by
        # Dirichlet's test, where it came out about 1.7*10^22.
        ("INT(COS(x)/(x^5*LN(x)^2), x, #e, inf)", "-0.002682882724"),
        ("INT(SIN(x)/LN(x), x, #e, inf)", "-0.6956721584"),
        # Divergent: tanh-sinh quadrature claimed about -7.2*10^27.
        ("INT(x*COS(x)/(x + 1), x, 0, inf)", "INT(x*COS(x)/(x + 1), x, 0, inf)"),
    ],
)
def test_a_numeric_integral_is_approximated_by_quadrature(text, expected):
    assert simp(text, APPROXIMATE) == expected


@pytest.mark.parametrize(
    "integral",
    [
        # Divergent at the infinite end, by orders of magnitude and by a logarithm.
        "INT(#e^(t*(t - 1)), t, 0, inf)",
        "INT(1/(LN(t + 2) + t), t, 0, inf)",
        # Divergent at a pole at an end, and at one inside.
        "INT(1/(SIN(t) + t), t, 0, 1)",
        "INT(1/(COS(t) - t), t, 0, 1)",
        # Convergent, about `1.7*10^-6`, with a peak so narrow that every sample misses it
        # and is below the exponentials computed.
        "INT(#e^(-10^12*(t - 0.3)^2)*COS(SIN(t)), t, 0, 1)",
        # Opposite poles in a finite interval.
        "INT(SIN(t)/(COS(t) - t^2), t, -2, 2)",
        # The sums and products diverge with the integrals of their terms.
        "SUM(1/(LN(k) + k), k, 1, inf)",
        "SUM(COS(k), k, 1, inf)",
        # The first term is below the precision, and the largest isn't.
        "SUM(#e^(-(k - 1000)^2), k, 1, inf)",
    ],
)
def test_a_value_without_digits_is_not_shown(integral):
    assert simp(f"APPROX({integral})") == integral


@pytest.mark.parametrize(
    "text",
    [
        # Divergent on both sides, which cancel: toward both ends, and at two poles.
        "INT((t + 1)/(LN(t^2 + 2) + t^2 + 1), t, -inf, inf)",
        # The same at two poles far out, about -20.1 and 20.1.
        "INT(t/((-LN(t^2 + 2) + t^2 - 400)*(t^2 + 1)), t, -inf, inf)",
    ],
)
def test_quadrature_rejects_cancellation_between_divergent_halves(text):
    # Exercise numerical convergence on the unevaluated integral, without
    # searching for a symbolic antiderivative first.
    integral = to_sympy(parse(text), Context())
    assert approximated(integral, APPROXIMATE) == integral


def test_fractional_tail_substitution_preserves_the_ray_and_avoids_poles():
    from rederive.engine.approximation import _stretched_tail

    x = sp.Symbol("x", real=True)
    root = x**sp.Rational(4, 3)
    tail = sp.Integral(1 / (root + sp.log(2 + x)), (x, 0, sp.oo))
    changed = _stretched_tail(tail)
    (u, low, high), = changed.limits
    assert (low, high) == (0, sp.oo)
    assert changed.function == 3*u**2 / (u**4 + sp.log(2 + u**3))
    pole = sp.Integral(1 / (root - 1), (x, 0, sp.oo))
    assert _stretched_tail(pole) == pole


def test_quadrature_requires_both_tails_of_an_odd_integrand_to_converge():
    # The symmetric samples cancel exactly in both cases. The first tail
    # decays as 1/(t log(t)^2), the second only as 1/t. Test the decision
    # on the initial estimates, before higher precision retries.
    convergent = to_sympy(parse("INT(t/(t^2*LN(t^2 + 2)^2 + 1), t, -inf, inf)"), Context())
    divergent = to_sympy(parse("INT(t/(LN(t^2 + 2) + t^2 + 1), t, -inf, inf)"), Context())
    assert by_quadrature(convergent, 10) == 0
    assert by_quadrature(divergent, 10) == divergent


def test_an_integral_is_found_at_one_digit():
    """The terms of the integrand cancel far out, which few digits can't tell."""
    assert simp("APPROX(INT(SQRT(t^4 + LN(t)) - t^2, t, 1, inf), 1)") == "0.5"


def test_a_divergent_integral_is_not_shown_at_one_digit():
    """Both ends diverge by a logarithm, with opposite signs."""
    integral = "INT(ZETA(2 - t) - ZETA(t + 2), t, -1, 1)"
    assert simp(f"APPROX({integral}, 1)") == integral


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Really 0: odd over a symmetric range, and by cancellation to the last digit.
        ("INT(SIN(t^3)*#e^(-t^2), t, -inf, inf)", "0"),
        ("INT(COS(t)*#e^SIN(t)*SIN(SIN(t)^3), t, 0, 2*pi)", "0"),
        # The same, with halves that converge by oscillation.
        ("INT(SIN(t)/LN(t^2 + 2), t, -inf, inf)", "0"),
        # Nearly 0: `2*pi*10^-30`, on top of what cancels.
        (
            "INT(10^-30 + COS(t)*#e^SIN(t)*SIN(SIN(t)^3), t, 0, 2*pi)",
            "6.283185307*10^-30",
        ),
        # A value far from 1 is found to its own digits.
        ("INT(10^-30*SIN(SIN(t)), t, 0, 1)", "4.306061031*10^-31"),
        ("INT(#e^(-t)/(1 + LN(t + 2)), t, 700, 800)", "1.304991723*10^-305"),
        ("INT(#e^(1000*SIN(t)), t, 0, 1)", "5.156168122*10^362"),
        # Terms that cancel, far out and next to 0.
        ("INT(SQRT(t^4 + LN(t)) - t^2, t, 1, inf)", "0.4980547592"),
        ("INT((#e^t - 1 - t)/t^2*COS(SIN(t)), t, 0, 1)", "0.5143112343"),
        # A fast oscillation and a sharp peak need more samples, and a slowly decreasing
        # integrand more precision.
        ("INT(SIN(1000*t)*#e^SIN(t), t, 0, 1)", "-0.0003035592665"),
        ("INT(COS(SIN(t))/(10^-4 + (t - 1/3)^2), t, 0, 1)", "292.7138670"),
        ("INT(1/(t^(11/10) + LN(t + 2)), t, 0, inf)", "9.957768556"),
        (
            "APPROX(INT(1/(t^2 + LN(t + 2)), t, 0, inf), 50)",
            "1.6424323321858506105107239173917404344125785340616",
        ),
    ],
)
def test_a_hard_integral_is_found_to_every_digit_shown(text, expected):
    assert simp(text if text.startswith("APPROX") else f"APPROX({text})") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 2.3842310290313717..., the `q`-Pochhammer symbol `(-1; 1/2)_inf/2`.
        ("PRODUCT(1 + 1/2^k, k, 1, inf)", "2.384231029"),
        # Cancellation with the first ten digits must leave ten more.
        ("PRODUCT(1 + 1/2^k, k, 1, inf) - 2.384231029", "3.137172414*10^-11"),
        ("PRODUCT(1 + 1/k!, k, 1, inf)", "3.682154136"),
        ("PRODUCT(1 + #e^(-k^2), k, 1, inf)", "1.393105085"),
        ("SUM(1/(k^2 + LN(k)), k, 1, inf)", "1.584620708"),
        # The terms are differences that cancel far out: the second sum is Euler's
        # constant.
        ("SUM(1 - COS(1/k), k, 1, inf)", "0.7787585795"),
        ("SUM(1/k - LN(1 + 1/k), k, 1, inf)", "0.5772156649"),
        ("PRODUCT(COS(1/k), k, 1, inf)", "0.3885361533"),
        # The terms are integrals themselves.
        ("SUM(INT(SIN(t^k), t, 0, 1)/2^k, k, 1, inf)", "0.3570287397"),
        # The first factor is negative, so its logarithm isn't real.
        ("PRODUCT(1 - 3/2^k, k, 1, inf)", "-0.05229889557"),
    ],
)
def test_an_infinite_series_is_found_to_every_digit_shown(text, expected):
    assert simp(f"APPROX({text})") == expected


def test_an_exact_closed_form_is_rounded_once():
    """A partial sum of the cosine series at 20 adds terms near 10^7 to about 0.4:
    rounded term by term, the digits that cancel are lost."""
    text = "SUBST(SUM((-1)^n*x^(2*n)/(2*n)!, n, 0, 30), x, 20)"
    assert simp(f"APPROX({text})") == "0.4080953868"
    assert simp(text, APPROXIMATE) == "0.4080953868"


def test_a_decimal_sum_keeps_its_coefficients():
    # A number goes in front of a sum only with the sum's whole content; otherwise into
    # the sum, which a decimal notation shows best.
    assert simp("(412.9563894*x + 412.9563894*y)*a", APPROXIMATE) == (
        "412.9563894*a*(x + y)"
    )
    assert simp("(3.1*x + 3.2*y)*a", APPROXIMATE) == "a*(3.1*x + 3.2*y)"


async def test_newtons_method_settling_on_an_integer_has_converged():
    # The carried iterates of x end a little above and a little below -1, shown as
    # -1.000000000 and -0.9999999999: both are -1 to the digits asked for, so the
    # iteration stops where Derive's does.
    session = Session()
    answer = await session.approx(
        "NEWTONS([3*x^2 + z - 10, x - 4*y^2 + 2*z + 15, x^2 + y^2 - 8], [x, y, z], "
        "[0, -2, -1])"
    )
    assert answer.text.endswith(
        "[-1.000000000, -2.645751311, 7], [-1, -2.645751311, 7]]"
    )
