"""Tests of the Factor command.

Like the Simplify cases, these compare text in to text out, since the displayed text is
what the command promises.

Nearly all cases come from what the original actually prints, even where the manual
disagrees. Where the engine's form differs (term order, an equivalent spelling), the
engine's form is recorded and the case says so; nothing is weakened to make a test pass.
"""

from __future__ import annotations

import math
import time

import pytest
import sympy as sp
from simplifying import simp

from rederive.engine import factoring, reach
from rederive.engine.computing import Amount, Context, Definition, factor, simplify
from rederive.engine.context import Precision
from rederive.engine.matrix_factoring import MATRIX_AMOUNTS
from rederive.model.session import Session
from rederive.syntax import FunctionDeclaration, ParseState, parse_expression

TRIVIAL = Amount.TRIVIAL
SQUAREFREE = Amount.SQUAREFREE
RATIONAL = Amount.RATIONAL
RADICAL = Amount.RADICAL
COMPLEX = Amount.COMPLEX

APPROXIMATE = Context().with_precision(Precision.APPROXIMATE)


def parse(text, state=None):
    return parse_expression(text, state or ParseState()).node


def fact(text, amount=RATIONAL, variables=(), context=None):
    """Factor `text` and return it as the worksheet would show it."""
    return factor(parse(text), context or Context(), amount, variables).text


# -- the five amounts ---------------------------------------------------------

# Every expected value below is the original's answer, factor order included: of two
# factors differing only in a coefficient's sign, the positive one comes first, as in
# `x^2 - 4` -> `(x + 2)*(x - 2)`.
AMOUNTS = [
    # Trivial puts the expression over a common denominator and pulls out the gcd of
    # the coefficients and the lowest power of each variable.
    ("3 - 1/(x + 2)", TRIVIAL, "(3*x + 5)/(x + 2)"),
    ("6*x^2 + 10*x^3/y", TRIVIAL, "2*x^2*(5*x + 3*y)/y"),
    ("2*x^3 - 12*x^2 + 18*x", TRIVIAL, "2*x*(x^2 - 6*x + 9)"),
    # A numeric denominator stays under the sum it divides.
    ("x^2/4 + 3", TRIVIAL, "(x^2 + 12)/4"),
    # Exponentials are content as powers of variables are, with the least exponent in
    # each term of the exponents taken out. ODE.MTH's `BARE` relies on it.
    ("a*#e^(2*t) - #e^(2*t - b)", TRIVIAL, "#e^(2*t - b)*(a*#e^b - 1)"),
    ("a*#e^(x - y) + c*#e^(x + y)", TRIVIAL, "#e^(x - y)*(c*#e^(2*y) + a)"),
    ("#e^(x + 1) - 1", TRIVIAL, "#e^(x + 1) - 1"),
    # Squarefree also splits off perfect powers, and stops there.
    ("2*x^3 - 12*x^2 + 18*x", SQUAREFREE, "2*x*(x - 3)^2"),
    ("x^4 + 2*x^3 - 3*x^2 - 8*x - 4", SQUAREFREE, "(x + 1)^2*(x^2 - 4)"),
    ("x^2/4 + x/3 + 1", SQUAREFREE, "(3*x^2 + 4*x + 12)/12"),
    # Rational also splits products of sums.
    ("x^4 + 2*x^3 - 3*x^2 - 8*x - 4", RATIONAL, "(x + 2)*(x - 2)*(x + 1)^2"),
    ("4*x^2 - 9", RATIONAL, "(2*x + 3)*(2*x - 3)"),
    ("x^2 - 5*x + 6", RATIONAL, "(x - 2)*(x - 3)"),
    ("x^2 - y^2", RATIONAL, "(x + y)*(x - y)"),
    # raDical also allows fractional powers of numbers.
    ("x^2 - 2", RADICAL, "(x + SQRT(2))*(x - SQRT(2))"),
    ("x^4 - 4", RADICAL, "(x + SQRT(2))*(x - SQRT(2))*(x^2 + 2)"),
    # Complex also allows complex numbers.
    ("x^2 + 2", COMPLEX, "(x + SQRT(2)*#i)*(x - SQRT(2)*#i)"),
]


@pytest.mark.parametrize(("text", "amount", "expected"), AMOUNTS, ids=str)
def test_the_amount_says_how_far_to_go(text, amount, expected):
    assert fact(text, amount) == expected


def test_squarefree_stops_at_equal_powers():
    """The manual's example of Squarefree deliberately stopping short.

    `x^2 - 4` stays whole because `x + 2` and `x - 2` appear to the same power; only
    Rational splits it.
    """
    text = "x^4 + 2*x^3 - 3*x^2 - 8*x - 4"
    assert fact(text, SQUAREFREE) == "(x + 1)^2*(x^2 - 4)"
    assert fact(text, RATIONAL) == "(x + 2)*(x - 2)*(x + 1)^2"


def test_rational_is_the_default_amount():
    assert fact("x^2 - 5*x + 6") == fact("x^2 - 5*x + 6", RATIONAL)


def test_an_amount_never_undoes_the_one_before_it():
    """Each amount does everything the one before it does, and then more."""
    text = "2*x^3 - 12*x^2 + 18*x"
    assert fact(text, TRIVIAL) == "2*x*(x^2 - 6*x + 9)"
    for amount in (SQUAREFREE, RATIONAL, RADICAL, COMPLEX):
        assert fact(text, amount) == "2*x*(x - 3)^2"


# -- what only the roots can split --------------------------------------------


def test_a_radical_factor_keeps_a_real_quadratic_whole():
    """raDical factors as far as the reals allow, not "fully split or give up".

    `x^3 - 2` has one real root and a conjugate pair. The pair gives no real linear
    factors, but its product is a real quadratic, which is kept.
    """
    assert fact("x^3 - 2", RADICAL) == "(x - 2^(1/3))*(x^2 + 2^(1/3)*x + 2^(2/3))"


def test_a_complex_factor_splits_the_pair_a_radical_one_keeps():
    assert fact("x^2 + 2", RADICAL) == "x^2 + 2"
    assert fact("x^2 + 2", COMPLEX) == "(x + SQRT(2)*#i)*(x - SQRT(2)*#i)"


def test_the_reals_reach_further_than_one_quadratic():
    # Derive prints the same two quadratics, but writes the `x` coefficients as
    # `1/2 - SQRT(5)/2` where the engine writes a single fraction.
    assert fact("x^5 - 1", RADICAL) == (
        "(x - 1)*(x^2 + (SQRT(5) + 1)*x/2 + 1)*(x^2 + (1 - SQRT(5))*x/2 + 1)"
    )


def test_a_root_nobody_can_place_is_treated_as_real():
    """The quadratic formula, with nothing known about a, b or c.

    Derive splits this, so a root that can't be *shown* to be real must be allowed. The
    form is the original's (4.6, p.79): each factor puts the root's sign in the operator
    rather than on the numerator's leading term.
    """
    assert fact("a*x^2 + b*x + c", RADICAL, ("x",)) == (
        "a*(x + (SQRT(b^2 - 4*a*c) + b)/(2*a))*(x - (SQRT(b^2 - 4*a*c) - b)/(2*a))"
    )


def test_a_factor_whose_roots_are_unknown_stays_whole():
    """A quintic with no radical solution is left alone, not approximated."""
    assert fact("x^5 - x + 1", RADICAL) == "x^5 - x + 1"


def test_an_irreducible_cubic_with_three_real_roots_splits_over_the_reals():
    """The casus irreducibilis, which Cardano's formula can only write using `#i`.

    All three roots are real, but Cardano writes them as nested radicals around an
    imaginary unit that can't be simplified away, which is unreadable. Viete's
    trigonometric form is visibly real, and it is what Derive prints.
    """
    assert fact("x^3 - 3*x + 1", RADICAL) == (
        "(x + 2*COS(pi/9))*(x - 2*COS(2*pi/9))*(x - 2*COS(4*pi/9))"
    )


# -- the factorization variables ----------------------------------------------


def test_naming_fewer_variables_leaves_the_rest_alone():
    """Per the manual, a subexpression free of the factorization variables is neither
    expanded nor factored."""
    text = "x^2*y^2 - x^2 - y^4 + y^2"
    assert fact(text, RATIONAL, ("x", "y")) == "(x + y)*(x - y)*(y + 1)*(y - 1)"
    assert fact(text, RATIONAL, ("x",)) == "(x + y)*(x - y)*(y^2 - 1)"


def test_similar_powers_of_a_factoring_variable_are_collected():
    text = "x^2*y^4 - 2*x^2*y^2 + x^2 + 2*x*y^2 - 2*x + 1"
    assert fact(text, RATIONAL, ("x",)) == "(x*(y^2 - 1) + 1)^2"


def test_naming_every_variable_is_naming_none():
    text = "x^2*y^2 - x^2 - y^4 + y^2"
    assert fact(text, RATIONAL, ("x", "y")) == fact(text, RATIONAL)


def test_a_variable_the_expression_does_not_mention_selects_nothing():
    assert fact("x^2 - 4", RATIONAL, ("z",)) == fact("x^2 - 4", RATIONAL)


def test_a_polynomial_in_something_that_is_not_a_variable():
    """With no variables given, sympy picks its own generator, so this factors in
    `SIN(x)`; in `x` it wouldn't factor at all."""
    assert fact("SIN(x)^2 - 4", RATIONAL) == "(SIN(x) - 2)*(SIN(x) + 2)"


def test_factor_extracts_a_whole_logarithm():
    assert fact("x*LN(2*x^2+2)+LN(2*x^2+2)") == "(x + 1)*LN(2*(x^2 + 1))"
    assert fact("SIN(LN(2*x+2))", SQUAREFREE) == "SIN(LN(2*(x + 1)))"


def test_vector_content_keeps_a_whole_logarithm():
    assert simp("FACTOR([LN(2*x^2+2),2*LN(2*x^2+2)])") == "[1, 2]*LN(2*(x^2 + 1))"


# -- numbers ------------------------------------------------------------------

NUMBERS = [
    ("1234567890", "2*3^2*5*3607*3803"),
    ("1234567890/49", "2*3^2*5*3607*3803/7^2"),
    ("10!", "2^8*3^4*5^2*7"),
    ("-12", "-2^2*3"),
    # Nothing to decompose.
    ("7", "7"),
    ("1/7", "1/7"),
    ("0", "0"),
    ("1", "1"),
    ("-1", "-1"),
]


@pytest.mark.parametrize(("text", "expected"), NUMBERS, ids=str)
def test_a_number_is_its_prime_decomposition(text, expected):
    assert fact(text) == expected


def test_the_amount_does_not_reach_a_number():
    """Which is why the original doesn't ask for an amount when the expression is a
    number. The matrix amounts, which the original lacks, factor no number."""
    for amount in set(Amount) - set(MATRIX_AMOUNTS):
        assert fact("1234567890", amount) == "2*3^2*5*3607*3803"


def test_a_number_no_trial_division_reaches_is_decomposed_anyway():
    """The search is unbounded, so semiprimes beyond trial division still split.

    These are out of reach of both trial division and Fermat's method (the factors are
    far apart); elliptic-curve factorization finds them. Sympy disables that whenever
    it is given a `limit`, so a bounded search would leave them unfactored.
    """
    assert fact("2^101 - 1") == "7432339208719*341117531003194129"
    assert fact("2^128 + 1") == "59649589127497217*5704689200685129054721"


def test_a_large_factorial_is_decomposed():
    assert fact("54!") == (
        "2^50*3^26*5^12*7^8*11^4*13^4*17^3*19^2*23^2*29*31*37*41*43*47*53"
    )


def test_the_decomposition_is_the_number_it_came_from():
    assert simplify(parse(fact("54!"))).text == str(math.factorial(54))


def test_a_numeral_longer_than_the_interpreter_converts_by_default():
    """Any number the printer can write, the parser can read back.

    By default CPython converts at most 4300 digits between int and str, and `5000!`
    has 16326. Factoring Simplify's printed answer has to parse all of it.
    """
    written = simplify(parse("5000!")).text
    assert written == str(math.factorial(5000))
    assert fact(written) == fact("5000!")


def test_a_number_that_is_no_rational_has_no_decomposition():
    assert fact("SQRT(2)") == "SQRT(2)"
    assert fact("pi") == "pi"


def test_a_polynomials_coefficients_are_not_decomposed():
    """Per the manual, factoring a polynomial leaves its numeric coefficients alone."""
    assert fact("12*x^2 - 12") == "12*(x + 1)*(x - 1)"


# -- what an entry is built out of --------------------------------------------


def test_a_relation_is_factored_side_by_side():
    assert fact("x^2 - 5*x + 6 = 0") == "(x - 2)*(x - 3) = 0"


def test_a_vector_is_factored_element_by_element():
    assert fact("[x^2 - 1, 2*x + 2]") == "[(x + 1)*(x - 1), 2*(x + 1)]"


def test_a_matrix_is_factored_element_by_element():
    assert fact("[[x^2 - 1, 0], [0, x^2 - 4]]") == (
        "[[(x + 1)*(x - 1), 0], [0, (x + 2)*(x - 2)]]"
    )


def test_an_assignment_keeps_its_shape():
    assert fact("w := x^2 - 1") == "w := (x + 1)*(x - 1)"


# -- precision ----------------------------------------------------------------


def test_rounding_happens_after_factoring_not_before():
    """Approximate mode has to find SQRT(2) before it can show 1.41421.

    Rounding first would leave nothing to factor, so precision applies to the answer,
    not the input.
    """
    assert fact("x^2 - 2", RADICAL, context=APPROXIMATE) == (
        "(x + 1.414213562)*(x - 1.414213562)"
    )
    assert fact("x^2 + 2", COMPLEX, context=APPROXIMATE) == (
        "(x + 1.414213562*#i)*(x - 1.414213562*#i)"
    )


def test_an_exact_factorization_is_exact():
    assert fact("x^2 - 2", RADICAL) == "(x + SQRT(2))*(x - SQRT(2))"


@pytest.mark.parametrize("mode", list(Precision), ids=str)
def test_a_decomposition_is_never_rounded(mode):
    """No precision mode rounds a prime decomposition; the original prints it whole in
    Approximate mode too.

    Rounding would lose not just the factors but the number: six significant digits of
    `1234567890` is a different integer.
    """
    context = Context(precision=mode)
    assert fact("1234567890", context=context) == "2*3^2*5*3607*3803"
    assert fact("1/3", context=context) == "1/3"


def test_rounding_reaches_the_factors_beside_a_decomposition():
    """Precision applies per scalar, so one entry can hold both an exact decomposition
    and a rounded factorization."""
    assert fact("[1234567890, x^2 - 2]", RADICAL, context=APPROXIMATE) == (
        "[2*3^2*5*3607*3803, (x + 1.414213562)*(x - 1.414213562)]"
    )


# -- the promises -------------------------------------------------------------

# One of every kind of expression the parser produces. None may raise; the result
# doesn't matter.
TOTAL = [
    "x",
    "?",
    "1/0",
    "INT(#e^(x^2), x)",
    "DIF(F(x)^3, x)",
    "LIM(SIN(x)/x, x, 0)",
    "SUM(k^2, k, 1, n)",
    "SOLVE(x^2 = 2, x)",
    "IF(x > 0, x, -x)",
    "x :epsilon Real [0, inf)",
    "F(y) := y^2 - 1",
    "[[1, 2], [3, 4]]",
    "x > 1 AND x < 3",
    "#e^(#i*pi)",
    "(x^2 - 1)^(1/3)",
    "RANDOM(5)",
    "x^2 - 1 = y^2 - 1",
]


@pytest.mark.parametrize("text", TOTAL, ids=str)
@pytest.mark.parametrize("amount", list(Amount), ids=str)
def test_factoring_never_raises(text, amount):
    factor(parse(text), Context(), amount)


@pytest.mark.parametrize(("text", "amount", "expected"), AMOUNTS, ids=str)
def test_factoring_an_answer_again_changes_nothing(text, amount, expected):
    once = factor(parse(text), Context(), amount)
    assert factor(once.node, Context(), amount).text == once.text


# -- FACTOR as an authored function -------------------------------------------

# `FACTOR(u, amount, x, y, ...)` is the command written as a function, evaluated by
# Simplify. Every expected value is the original's answer for that line.
HEADS = [
    ("FACTOR(4*x^3 - 8*x^2 - 11*x - 3, Rational, x)", "(x - 3)*(2*x + 1)^2"),
    ("FACTOR(x^2 - 1)", "(x + 1)*(x - 1)"),
    ("FACTOR(x^2 - 2, raDical)", "(x + SQRT(2))*(x - SQRT(2))"),
    ("FACTOR(x^4 + 1, raDical)", "(x^2 + SQRT(2)*x + 1)*(x^2 - SQRT(2)*x + 1)"),
    ("FACTOR(x^3 - 2, raDical)", "(x - 2^(1/3))*(x^2 + 2^(1/3)*x + 2^(2/3))"),
    ("FACTOR(x^2 + 1, Complex)", "(x + #i)*(x - #i)"),
    ("FACTOR(10!)", "2^8*3^4*5^2*7"),
    ("FACTOR([x^2 - 1, 2*x + 2], Trivial)", "[x^2 - 1, 2*(x + 1)]"),
    ("FACTOR(2*x^3 - 12*x^2 + 18*x, Trivial)", "2*x*(x^2 - 6*x + 9)"),
    (
        "FACTOR(x^2*y^2 - x^2 - y^4 + y^2, Rational, x)",
        "(x + y)*(x - y)*(y^2 - 1)",
    ),
]


@pytest.mark.parametrize(("text", "expected"), HEADS, ids=str)
def test_simplify_evaluates_a_factor_head(text, expected):
    assert simplify(parse(text), Context()).text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A vector's content is pulled out, with no amount or Trivial; Trivial pulls
        # out no sum. Any other amount factors each element.
        ("FACTOR([10, 100, 1000])", "10*[1, 10, 100]"),
        ("FACTOR([10, 100, 1000], Trivial)", "10*[1, 10, 100]"),
        ("FACTOR([x^2 - 1, 2*x + 2])", "(x + 1)*[x - 1, 2]"),
        ("FACTOR([[2, 4], [6, 8]])", "2*[[1, 2], [3, 4]]"),
        (
            "FACTOR([2*r*COS(t)/3 - 2*r*COS(t)^2/3, 2*r*SIN(t)/3 - 2*r*SIN(t)*COS(t)/3])",
            "2*r*(COS(t) - 1)*[-COS(t), -SIN(t)]/3",
        ),
        ("FACTOR([1, 2, 4, 8, 16], Number)", "[1, 2, 2^2, 2^3, 2^4]"),
        ("VECTOR(FACTOR(k), k, 2005, 2006)", "[5*401, 2*17*59]"),
        # A set's elements are factored each, as they are expanded.
        ("FACTOR({x^2 - 1})", "{(x + 1)*(x - 1)}"),
        ("FACTOR({x^2 - 1, (x + 1)*(x - 1)})", "{(x + 1)*(x - 1)}"),
        # A logical expression factors to its conjunctive normal form.
        ("FACTOR(p OR q AND r)", "(p OR q) AND (p OR r)"),
        ("FACTORS(p OR q AND r)", "[p OR q, p OR r]"),
        # A relation has its sides factored, then is decided where its sides decide it.
        ("FACTOR(a = a - x)", "a = a - x"),
        ("FACTOR(x^2 + 5*x + 25/4 = 1/4)", "(2*x + 5)^2/4 = 1/4"),
        ("FACTOR(x^2 - 1 = (x - 1)*(x + 1))", "true"),
        ("FACTOR(-12)", "-2^2*3"),
        ("FACTOR(x^2 - 3, Radical)", "(x + SQRT(3))*(x - SQRT(3))"),
    ],
    ids=str,
)
def test_factor_takes_vectors_sets_formulas_and_relations(text, expected):
    assert simplify(parse(text), Context()).text == expected


def test_a_definition_factors_what_its_calls_give_it():
    context = Context(functions={"F": Definition(("u",), parse("FACTOR(u)"))})
    state = ParseState()
    state.declare(FunctionDeclaration("F"))
    shown = simplify(parse("F(u) := FACTOR(u)", state), context, state).text
    assert shown == "F(u) := FACTOR(u)"
    assert simplify(parse("F(x^2 - 1)", state), context, state).text == (
        "(x + 1)*(x - 1)"
    )


def test_a_factor_head_splits_what_the_radicals_split():
    # Two rational quadratics, each split by its own square root.
    assert simplify(parse("FACTOR(x^4 - 5*x^2 + 6, raDical)"), Context()).text == (
        "(x + SQRT(2))*(x + SQRT(3))*(x - SQRT(2))*(x - SQRT(3))"
    )
    # A polynomial with radical coefficients is factored over their field, even at the
    # default amount.
    assert simplify(parse("FACTOR(x^2 - x*SQRT(2) - x + SQRT(2))"), Context()).text == (
        "(x - 1)*(x - SQRT(2))"
    )


def test_the_amount_argument_may_be_left_out():
    assert simplify(parse("FACTOR(x^2 - 1)"), Context()).text == (
        simplify(parse("FACTOR(x^2 - 1, Rational)"), Context()).text
    )


def test_a_factor_head_is_factored_where_it_stands():
    """`FACTOR` may be part of a larger expression."""
    assert simplify(parse("2*FACTOR(x^2 - 1)"), Context()).text == (
        "2*(x + 1)*(x - 1)"
    )


def test_arithmetic_on_a_factored_equation_applies_to_both_sides():
    """As on any equation; the factored form is kept where nothing is done to it. The
    equation that results is rearranged as any is that isn't typed at the top level
    (Derive 6.10 gives `3*(x = -1 OR x = 1)`, see `pipeline._commanded`)."""
    assert simplify(parse("3*FACTOR(x^2 - 1 = 0)"), Context()).text == (
        "(x + 1)*(x - 1) = 0"
    )
    assert simplify(parse("1 + FACTOR(x^2 - 1 = x)"), Context()).text == "x^2 = x + 1"


def test_a_factor_head_in_a_sum_is_the_sum_s_to_write():
    """A sum is written in normal form regardless of its terms, so a factored polynomial
    in it is multiplied out; a factored number is not a polynomial and stays. Checked
    against the original."""
    assert simplify(parse("FACTOR(x^2 - 1) + x^3"), Context()).text == "x^3 + x^2 - 1"
    assert simplify(parse("x*FACTOR(x^2 - 1) + 1"), Context()).text == "x^3 - x + 1"
    assert simplify(parse("FACTOR(12) + 1"), Context()).text == "2^2*3 + 1"


def test_nothing_later_undoes_a_factor_head():
    """A top-level FACTOR command owns the form of its answer."""
    assert simplify(parse("FACTOR(x^2 - 4)"), Context()).text == "(x + 2)*(x - 2)"


def test_a_word_that_names_no_amount_is_not_an_amount():
    """`Turing` is a Derive 6 matrix factorization this engine doesn't implement. It
    must not be read as an amount, and must not raise."""
    simplify(parse("FACTOR(w, Turing)"), Context())


def test_factors_of_a_number_are_its_primes_with_their_exponents():
    # FACTORS factors a number itself, giving base and exponent pairs.
    assert simplify(parse("FACTORS(10!)"), Context()).text == (
        "[[2, 8], [3, 4], [5, 2], [7, 1]]"
    )


async def test_an_integer_that_is_no_number_has_no_known_factors():
    """The factors of an integer are its primes, unknown until it is a number, so
    `FACTORS(FLOOR(x))` stands rather than make `FLOOR(x)` a prime, and so does the
    library's `EULER_PHI` over it, which would otherwise be `FLOOR(x) - 1`. A step is
    an integer too, but a factor like any other."""
    session = Session()
    for text, answer in [
        ("FACTORS(FLOOR(x))", "FACTORS(FLOOR(x))"),
        ("FACTORS(FLOOR(x) + 1)", "FACTORS(FLOOR(x) + 1)"),
        ("EULER_PHI(FLOOR(x))", "EULER_PHI(FLOOR(x))"),
        ("FACTORS(STEP(t - 2))", "[[SIGN(t - 2)/2 + 1/2, 1]]"),
        ("FACTORS(x)", "[[x, 1]]"),
    ]:
        assert (await session.simplify(text)).text == answer, text
    session.author("n :ε Integer")
    assert (await session.simplify("FACTORS(n)")).text == "FACTORS(n)"


async def test_a_factored_number_held_by_a_program_is_a_number_to_compute_with():
    """`FACTOR(6)` shows `2*3`; as an operand or an argument it is 6 again."""
    session = Session()
    session.author("f(u) := PROG(u := FACTOR(u), [MOD(u, 4), GCD(u, 4), u + 1])")
    assert (await session.simplify("f(6)")).text == "[2, 2, 7]"
    assert simplify(parse("[FACTOR(6), MOD(FACTOR(6), 4)]"), Context()).text == (
        "[2*3, 2]"
    )


def test_the_factors_of_a_factored_number_are_its_prime_powers():
    """Factor's answer is the number it factors, so FACTORS of it is the number's
    pairs; the denominator's primes have negative exponents and a negative number's
    sign comes first."""
    assert simplify(parse("FACTORS(FACTOR(360))"), Context()).text == (
        "[[2, 3], [3, 2], [5, 1]]"
    )
    assert simplify(parse("FACTORS(FACTOR(12/35))"), Context()).text == (
        "[[2, 2], [3, 1], [5, -1], [7, -1]]"
    )
    assert simplify(parse("FACTORS(FACTOR(-12))"), Context()).text == (
        "[[-1, 1], [2, 2], [3, 1]]"
    )


def test_a_subtree_is_factored_on_its_own():
    """Factor works on any subtree, so the session can factor the user's selection."""
    node = parse("(x^2 - 1) + SIN(z)")
    part = node.children[0]
    assert factor(part, Context(), RATIONAL).text == "(x + 1)*(x - 1)"


# -- the Pythagorean identity -------------------------------------------------


def test_a_pythagorean_difference_becomes_a_single_square():
    assert fact("SIN(x)^2 - 1") == "-COS(x)^2"


def test_simplify_reduces_a_pythagorean_difference():
    """Derive's Simplify turns `SIN(x)^2 - 1` into `-COS(x)^2`, a cancellation of one
    term, so Factor shows it too."""
    assert simplify(parse("SIN(x)^2 - 1"), Context()).text == "-COS(x)^2"


# -- a matrix as a product of matrices ----------------------------------------

MATRICES = [
    (
        "FACTOR([[5, 1], [12, 3]], Schmidt)",
        "[[5/13, -12/13], [12/13, 5/13]] . [[13, 41/13], [0, 3/13]]",
    ),
    (
        "FACTORS([[5, 1], [12, 3]], Schmidt)",
        "[[[5/13, -12/13], [12/13, 5/13]], [[13, 41/13], [0, 3/13]]]",
    ),
    (
        "FACTOR([[1, 0], [0, x - 2]], Turing)",
        "[[1, 0], [0, 1]] . [[1, 0], [0, 1]] . [[1, 0], [0, x - 2]] . [[1, 0], [0, 1]]"
        " . [[1, 0], [0, 1]]",
    ),
    # The pivot is the number of largest magnitude in its column, before any symbolic
    # entry.
    (
        "FACTORS([[x, 3, 1], [2, 5, 3], [3, 3, 2]], Turing)",
        "[[[0, 0, 1], [0, 1, 0], [1, 0, 0]], [[1, 0, 0], [2/3, 1, 0], [x/3, 1 - x/3, 1]],"
        " [[3, 0, 0], [0, 3, 0], [0, 0, -x/9 - 2/3]], [[1, 1, 2/3], [0, 1, 5/9], [0, 0,"
        " 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]]",
    ),
    # A row without a pivot has 1 in the diagonal factor, and the last factor is the
    # reduced echelon form.
    (
        "FACTORS([[1, 2], [2, 4]], Turing)",
        "[[[0, 1], [1, 0]], [[1, 0], [1/2, 1]], [[2, 0], [0, 1]], [[1, 0], [0, 1]], [[1,"
        " 2], [0, 0]]]",
    ),
    (
        "FACTOR([[1, 2, 3], [4, 5, 6]], Turing)",
        "[[0, 1], [1, 0]] . [[1, 0], [1/4, 1]] . [[4, 0], [0, 3/4]] . [[1, 5/4], [0, 1]]"
        " . [[1, 0, -1], [0, 1, 2]]",
    ),
    # Columns of full rank give orthonormal columns; dependent ones a permutation.
    (
        "FACTOR([[1, 1], [1, 0], [0, 1]], Schmidt)",
        "[[SQRT(2)/2, SQRT(6)/6], [SQRT(2)/2, -SQRT(6)/6], [0, SQRT(6)/3]] . [[SQRT(2),"
        " SQRT(2)/2], [0, SQRT(6)/2]]",
    ),
    (
        "FACTOR([[0, 1, 0], [0, 2, 1]], Schmidt)",
        "[[SQRT(5)/5, -2*SQRT(5)/5], [2*SQRT(5)/5, SQRT(5)/5]] . [[SQRT(5), 2*SQRT(5)/5,"
        " 0], [0, SQRT(5)/5, 0]] . [[0, 1, 0], [0, 0, 1], [1, 0, 0]]",
    ),
    # An entry that only its value at a point shows not to be zero everywhere is a
    # pivot for `FACTOR` as for `FACTORS`.
    (
        "FACTOR([[SIN(x), 1], [1, 1]], Turing)",
        "[[0, 1], [1, 0]] . [[1, 0], [SIN(x), 1]] . [[1, 0], [0, 1 - SIN(x)]] . "
        "[[1, 1], [0, 1]] . [[1, 0], [0, 1]]",
    ),
    ("FACTOR(x^2 - 1, Turing)", "FACTOR(x^2 - 1, Turing)"),
    ("FACTORS(x^2 - 1, Schmidt)", "FACTORS(x^2 - 1, Schmidt)"),
    ("FACTOR([[0, 0], [0, 0]], Schmidt)", "FACTOR([[0, 0], [0, 0]], Schmidt)"),
    # `ACOS(1/3) - 2*ATAN(SQRT(2)/2)` is zero, which nothing here proves: a number has
    # no generic value, so neither the pivot nor the column's dependence is decided.
    (
        "FACTOR([[ACOS(1/3) - 2*ATAN(SQRT(2)/2), 1], [0, 1]], Turing)",
        "FACTOR([[ACOS(1/3) - 2*ATAN(SQRT(2)/2), 1], [0, 1]], Turing)",
    ),
    (
        "FACTOR([[ACOS(1/3) - 2*ATAN(SQRT(2)/2), 0], [0, 1]], Schmidt)",
        "FACTOR([[ACOS(1/3) - 2*ATAN(SQRT(2)/2), 0], [0, 1]], Schmidt)",
    ),
]


@pytest.mark.parametrize(("text", "expected"), MATRICES, ids=str)
def test_a_matrix_factors_into_matrices(text, expected):
    assert simplify(parse(text), Context()).text == expected


@pytest.mark.parametrize(
    "matrix",
    [
        "[[5, 1], [12, 3]]",
        "[[x, 3, 1], [2, 5, 3], [3, 3, 2]]",
        "[[1, 2], [2, 4]]",
        "[[0, 1, 0], [0, 2, 1]]",
        "[[1, #i], [2, 1]]",
        "[[a, b], [c, d]]",
        "[[SQRT(2), 1], [1, SQRT(3)]]",
    ],
    ids=str,
)
@pytest.mark.parametrize("amount", ["Turing", "Schmidt"])
def test_the_factors_multiply_to_the_matrix(matrix, amount):
    product = simplify(parse(f"FACTOR({matrix}, {amount})"), Context())
    assert product.text.count(" . ") >= 1
    again = simplify(parse(f"{product.text} - {matrix}"), Context()).text
    assert set(again.replace("[", " ").replace("]", " ").replace(",", " ").split()) == {
        "0"
    }


def test_the_factor_command_factors_a_matrix():
    assert fact("[[5, 1], [12, 3]]", Amount.SCHMIDT) == (
        "[[5/13, -12/13], [12/13, 5/13]] . [[13, 41/13], [0, 3/13]]"
    )
    assert fact("[[1, 2], [2, 4]]", Amount.TURING).startswith("[[0, 1], [1, 0]] . ")


def test_the_factor_command_factors_what_simplifies_to_a_matrix():
    named = Context(assignments={"a": parse("[[5, 1], [12, 3]]")})
    expected = "[[5/13, -12/13], [12/13, 5/13]] . [[13, 41/13], [0, 3/13]]"
    assert fact("a", Amount.SCHMIDT, context=named) == expected
    assert fact("[[1, 0], [0, 1]] . a", Amount.SCHMIDT, context=named) == expected


@pytest.mark.parametrize(
    "text, amount, reason",
    [
        ("x^2 - 1", Amount.TURING, "The Turing factorization is only for a matrix"),
        ("[1, 2, 3]", Amount.SCHMIDT, "The Schmidt factorization is only for a matrix"),
        # The zero matrix has no Gram-Schmidt factors.
        (
            "[[0, 0], [0, 0]]",
            Amount.SCHMIDT,
            "No Schmidt factorization of this matrix was found",
        ),
    ],
)
def test_a_matrix_amount_says_why_it_factored_nothing(text, amount, reason):
    answer = factor(parse(text), Context(), amount)
    assert answer.unfactored == reason
    # Nothing is factored the way another amount would.
    assert answer.text == text


def test_an_amount_that_factors_says_nothing():
    assert factor(parse("x^2 - 1"), Context()).unfactored is None
    assert factor(parse("[[5, 1], [12, 3]]"), Context(), Amount.TURING).unfactored is None


def test_a_large_number_with_only_small_prime_factors_factors_at_once():
    """The small primes are divided out before the full search, which on such a number
    can run for minutes: this is `p - 1` for a prime built as one plus a product of
    small primes."""
    started = time.perf_counter()
    assert simp(
        "FACTOR(7212099401840532892586874237721019781165146032990399544640972757222354"
        "783231230180411255103619694592)"
    ) == (
        "2^15*853*8263*11677*13693*17519*27431*31699*33287*38921*40123*40627*46723*"
        "64871*75431*75479*76123*76717*81457*82003*94933*94993"
    )
    assert time.perf_counter() - started < 5


def test_a_sum_too_large_to_multiply_out_is_factored_only_trivially(monkeypatch):
    # Sympy factors each factor of the numerator and denominator multiplied out, of a
    # power its base alone.
    x, y = sp.symbols("x y")
    huge = (x + y) ** (10**400)
    assert not factoring._polynomials_within_reach(huge - 1)
    assert not factoring._polynomials_within_reach(x * huge - x)
    assert not factoring._polynomials_within_reach(1 / (huge - 1))
    assert factoring._polynomials_within_reach(huge * (x**2 - 1))
    # With the bound at ten terms, `(x + y)^20 - 1` is past it, and only the content
    # comes out.
    monkeypatch.setattr(reach, "EXPANSION", 10)
    monkeypatch.setattr(reach, "_CEILING", 11)
    assert simp("FACTOR(x*(x + y)^20 - x)") == "x*((x + y)^20 - 1)"
    assert simp("FACTOR((x + y)^20*(x^2 - 1))") == "(x + 1)*(x - 1)*(x + y)^20"
