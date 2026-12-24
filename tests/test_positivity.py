"""The sign oracle: what each of its proofs decides, and what it must leave undecided."""

import pytest
import sympy as sp
from simplifying import simp

from rederive.engine import budget, positivity
from rederive.engine import to_sympy  # noqa: F401 - installs sympy's sign handlers

q, x, y, z = sp.symbols("q x y z", real=True)
p = sp.Symbol("p", positive=True)
w = sp.Symbol("w", complex=True)

#: An expression with the signs its values take, or all three where that is not proved.
SIGNS = [
    # A number by its enclosure, or by the strict range of the error function.
    (sp.S.Zero, {0}),
    (sp.oo, {1}),
    (sp.sqrt(2) + sp.sqrt(3) - 3, {1}),
    (sp.erf(1) - 2, {-1}),
    (3 - 3 * sp.erf(2), {1}),
    # Numeric evaluation would decide these, but neither proof does.
    (sp.erf(1) - sp.S.Half, {-1, 0, 1}),
    (sp.besselj(0, 1), {-1, 0, 1}),
    # A polynomial in one variable, by its real roots and their multiplicities.
    (3 * q**2 - 2 * q + 3, {1}),
    (-(x**4) - x - 1, {-1}),
    (x**2 - 2 * x + 1, {0, 1}),
    (sp.Add(x**2, 2 * x, 1, -((x + 1) ** 2)), {0}),
    (x**2 + x - 1, {-1, 0, 1}),
    (x**3 + 1, {-1, 0, 1}),
    (x**4 + x + 1, {1}),
    (x**4 - 2 * x**2 * y**2 + y**4, {0, 1}),
    # One of degree two, by completing squares: the number left tells whether zero is
    # reached, and a variable without a square is linear.
    (x**2 + x * y + y**2 + 1, {1}),
    (x**2 - 2 * x * y + y**2 + 1, {1}),
    (-(x**2) + x * y - y**2 - z**2 - 1, {-1}),
    (x**2 + x * y + y**2, {0, 1}),
    (x**2 + 2 * x * y + y**2 + 2 * x + 2 * y + 1, {0, 1}),
    (x**2 + 3 * x * y + y**2 + 1, {-1, 0, 1}),
    (x**2 + y, {-1, 0, 1}),
    (x**2 + 2 * x * y + y**2 + 2 * y * z + z**2 + 1, {-1, 0, 1}),
    # Numbers that add up to one sign, beside terms that never have the other.
    (sp.erf(q) ** 2 + sp.sqrt(5) - 2, {1}),
    (sp.Abs(w) + sp.sqrt(5) - 2, {1}),
    (-sp.Abs(w) - sp.sqrt(5) + 2, {-1}),
    (sp.Abs(w) - sp.sqrt(5) + 2, {-1, 0, 1}),
    (x**2 + x * y + y**2 + sp.sqrt(2), {1}),
    (sp.sqrt(q**2 + 1) - q + 1, {1}),
    (sp.sqrt(q**2 + 1) - q - 1, {-1, 0, 1}),
    # A square root that outweighs the rest of a sum.
    (2 * sp.sqrt(q**2 + 1) - q - 1, {1}),
    (q - sp.sqrt(q**2 + 2), {-1}),
    (sp.sqrt(q**2 + 1) - 2 * q, {-1, 0, 1}),
    (sp.sqrt((x + y + z + q) ** 4 + 1) - (x + y + z + q) ** 2, {1}),
    (sp.sqrt((q + 1) ** 20 + 1) - (q + 1) ** 10, {1}),
    # The values of a function.
    (2 + sp.sin(x), {1}),
    (1 + sp.sin(x), {0, 1}),
    (sp.log(x**2 + 1), {0, 1}),
    (sp.atan(x) - 2, {-1}),
    # A complex variable has no sign, and neither has what is built of it.
    (w**2 + w + 1, {-1, 0, 1}),
]


@pytest.mark.parametrize(("expression", "expected"), SIGNS, ids=str)
def test_the_signs_an_expression_may_take(expression, expected):
    assert positivity.signs(expression) == expected
    assert positivity.signs(-expression) == {-sign for sign in expected}
    assert positivity.positive(expression) == (expected == {1})
    assert positivity.negative(expression) == (expected == {-1})
    assert positivity.nonnegative(expression) == (expected <= {0, 1})
    assert positivity.nonpositive(expression) == (expected <= {-1, 0})
    assert positivity.nonzero(expression) == (0 not in expected)


@pytest.mark.parametrize(
    "expression",
    [
        3 * q**2 - 2 * q + 3,
        x**2 + x * y + y**2 + 1,
        2 * sp.sqrt(q**2 + 1) - q - 1,
    ],
    ids=str,
)
def test_sympy_finds_a_sum_positive_as_the_oracle_does(expression):
    assert expression.is_positive is True
    assert (-expression).is_negative is True


def test_a_quadratic_form_in_many_variables_takes_little_work():
    """The squares are completed with division, which keeps the numbers short. Sympy's
    own test of the matrix, which doesn't divide, takes more than 100 thousand units for
    twenty variables."""
    many = sp.symbols("v:29", real=True)
    chain = sum(a**2 for a in many) + sum(a * b for a, b in zip(many, many[1:])) + 1
    found, work = budget.counted(lambda: positivity.signs(chain))
    assert found == {1}
    assert work < 5_000


def test_infinity_times_a_number_of_unknown_sign_bounds_nothing():
    """`(-1 + SQRT(3)*#i)^(-3/2)` is -SQRT(2)/4, which sympy knows only to be real. The
    sum is zero for every `p`, so no sign may be proved of it."""
    number = (sp.sqrt(3) * sp.I - 1) ** sp.Rational(-3, 2)
    total = -p - 2 * sp.sqrt(2) * number * p
    assert 0 in positivity.signs(total)


#: Results that rest on the oracle, each a fixed point of Simplify.
WRITTEN = [
    ("SIGN(2*SQRT(q^2 + 1) - q - 1)", "1"),
    ("SIGN(x^2 - 2*x*y + y^2 + 1)", "1"),
    ("SIGN(x^2 + x*y + y^2 + 1)", "1"),
    ("SIGN(x^2 + x*y + y^2)", "SIGN(x^2 + x*y + y^2)"),
    ("SIGN(1 + SIN(x))", "SIGN(SIN(x) + 1)"),
    ("SIGN(LN(x^2 + 1))", "SIGN(x^2)"),
    ("LN(x^3 - 1) - LN(x - 1)", "LN(x^2 + x + 1)"),
    ("LN(ERF(1)*x) - LN(x)", "LN(ERF(1))"),
    (
        "LN((q - 1)*(ERF(q)^2 + SQRT(5) - 2)) - LN(q - 1)",
        "LN(ERF(q)^2 + SQRT(5) - 2)",
    ),
    (
        "LN((x - 1)*(SQRT(q^2 + 1) - q + 1)) - LN(x - 1)",
        "LN(SQRT(q^2 + 1) - q + 1)",
    ),
    # That `1 + COS(x)` is nonnegative is not told to sympy, which would split the root.
    ("SQRT((1 + COS(x))*(1 - COS(x)))", "ABS(SIN(x))"),
    ("LN(2/(COS(x) + 1))", "LN(2/(COS(x) + 1))"),
]


@pytest.mark.parametrize(("text", "expected"), WRITTEN, ids=str)
def test_what_is_written_where_a_sign_is_proved(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected
