"""Additive relations consume completed coefficients in a single sum."""

import pytest
from simplifying import COMPLEX_X, simp


PAIR = "(x + 1)*ASIN(x) - x*ASIN(x) + ACOS(x)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (PAIR, "pi/2"),
        (f"{PAIR} + (y + 1)*ASIN(y) - y*ASIN(y) + ACOS(y)", "pi"),
        (f"SUM({PAIR}, x, 1, 2)", "pi"),
        (f"SIN({PAIR})", "1"),
        (f"{PAIR} + SIN((a + 1)*(t + 1))", "SIN((a + 1)*(t + 1)) + pi/2"),
        ("(x + 1)*ASIN(x) - ASIN(x) + x*ACOS(x) + x*y", "x*(2*y + pi)/2"),
        ("(x + 1)*ASIN(y) - x*ASIN(y) + ACOS(y)", "pi/2"),
        ("ASIN(2*x*(y + 1)) + ACOS(2*x*y + 2*x)", "pi/2"),
        ("ASIN(1/7) + ACOS(1/7)", "pi/2"),
        ("ASIN(x)*ASIN(y) + ASIN(y)*ACOS(x)", "pi*ASIN(y)/2"),
        ("ASIN(x) + ACOS(x) + ASIN(x)*ACOS(x)", "ASIN(x)*ACOS(x) + pi/2"),
        ("(x + 1)*ATAN(x) - x*ATAN(x) + ATAN(1/x)", "pi*SIGN(x)/2"),
    ],
)
def test_complements_after_collection(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


def test_a_reciprocal_pair_needs_a_real_argument_after_collection_too():
    text = "(x + 1)*ATAN(x) - x*ATAN(x) + ATAN(1/x)"
    assert simp(text, COMPLEX_X) == "ATAN(1/x) + ATAN(x)"
