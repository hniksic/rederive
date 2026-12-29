"""Bounds on the searches used to prove a transform."""

import pytest
from simplifying import simp

from rederive.engine import laplace


def test_a_large_power_can_use_the_formula_but_not_an_expansion(monkeypatch):
    # A sine to the 65th power introduces 66 exponential rates to combine
    # over one denominator. A higher plain power needs just one factorial.
    monkeypatch.setattr(laplace, "_by_the_table", lambda *args: pytest.fail("table lookup"))
    assert simp("LAPLACE(t^129, t, s)/129!") == "1/s^130"
    assert simp("LAPLACE(2*t^130 + 130*t^129, t, s)/130!") == "(s + 2)/s^131"
    assert simp("LAPLACE(t^130*#e^(2*t), t, 3)/130!") == "1"
    assert simp("INVERSE_LAPLACE(1/s^130, s, t)*129!") == "t^129"
    assert simp("INVERSE_LAPLACE((s+1)/s^130, s, t)*129!") == "t^129 + 129*t^128"
    text = "LAPLACE(SIN(t)^65, t, s)"
    assert simp(text) == text


def test_wave_products_are_reduced_before_counting_exponential_rates():
    text = "LAPLACE(SIN(t)^8*COS(t)^8, t, s)"
    answer = simp(text)
    assert answer == "40320/(s*(s^2 + 16)*(s^2 + 64)*(s^2 + 144)*(s^2 + 256))"
    assert simp(answer) == answer
    # 13*13 exceeds the limit, but the double angle needs only 13 rates.
    assert simp("LAPLACE(SIN(t)^12*COS(t)^12, t, 1)") == simp(
        "LAPLACE(SIN(2*t)^12, t, 1)/4096"
    )


def test_a_hyperbolic_product_has_the_growth_rate_of_its_double_angle():
    # The 17*17 apparent rates reduce to 17, from -32 through 32.
    product = "SINH(t)^16*COSH(t)^16"
    answer = simp(f"LAPLACE({product}, t, s)")
    assert answer == (
        "20922789888000/(s*(s^2 - 16)*(s^2 - 64)*(s^2 - 144)*(s^2 - 256)"
        "*(s^2 - 400)*(s^2 - 576)*(s^2 - 784)*(s^2 - 1024))"
    )
    assert simp(answer) == answer
    assert simp(f"LAPLACE({product}, t, 33)") == "32768/313541088226275"
    assert simp(f"LAPLACE({product}, t, 32)") == "inf"
    # Odd powers have no pole at zero and retain the sign of the argument.
    assert simp("LAPLACE(SINH(-t)^11*COSH(t)^11, t, s)") == (
        "-39916800/((s^2 - 4)*(s^2 - 36)*(s^2 - 100)*(s^2 - 196)*(s^2 - 324)*(s^2 - 484))"
    )


def test_different_harmonics_can_share_exponential_rates():
    # The 13*13 products have rates -36, -34, ..., 36. Pairing these
    # unlike arguments as a single double angle would change the integral.
    assert simp("LAPLACE(SINH(t)^12*COSH(2*t)^12, t, 40)") == (
        "11656578019/48506231130056294400"
    )


def test_high_powers_keep_conjugate_rates_without_expanding_the_numerator():
    # Euler's formulas give the difference for sine and the sum for cosine.
    assert simp("LAPLACE(t^130*SIN(t), t, s)/130!") == (
        "#i/(2*(s + #i)^131) - #i/(2*(s - #i)^131)"
    )
    assert simp("LAPLACE(t^129*COS(2*t), t, s)/129!") == (
        "1/(2*(s + 2*#i)^130) + 1/(2*(s - 2*#i)^130)"
    )
    assert simp("LAPLACE(t^130*SIN(t), t, 1)/130!") == simp("1/2^66")


def test_a_monomial_can_be_set_aside_only_where_its_transform_converges():
    # The degree exceeds the limit for a general transform. Only the
    # sine needs the table, and the power formula needs a positive s.
    assert simp("LAPLACE(t^130 + SIN(t), t, s) - 130!/s^131") == "1/(s^2 + 1)"
    assert simp("LAPLACE(t^130 + SIN(t), t, 1) - 130!") == "1/2"
    assert simp("LAPLACE(t^130 + SIN(t), t, -1)") == "LAPLACE(SIN(t) + t^130, t, -1)"


def test_a_sparse_denominator_is_checked_before_partial_fractions(monkeypatch):
    # A polynomial with just two terms can have a large dense representation.
    monkeypatch.setattr(laplace, "_in_parts", lambda *args: pytest.fail("partial fractions"))
    text = "INVERSE_LAPLACE(1/(s^2049 + 1), s, t)"
    assert simp(text) == text
