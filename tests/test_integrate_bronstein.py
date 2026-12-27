"""Integrals from Bronstein's table that Simplify answers correctly.

The cases come from `BRONSTEIN-INTEGRALS.md`: Bronstein & Semendyayev's table of basic
integrals, the worked examples of the integration methods, the numbered table of
indefinite integrals, and the table of definite integrals. Each case pairs the integral
as transcribed with the text the worksheet shows.

The numbered table often varies just a sign or a power. Keep examples from each
family alongside the basic table, worked examples and definite integrals. The tests
in `test_integrate.py` cover individual rules and their limits.

Every expected value was verified before being recorded, not copied from the engine:
antiderivatives by numerical differentiation at points where the integrand is real,
definite integrals against the book's value or quadrature. The form is what is pinned,
so a failure may be a correct answer written differently; check it by differentiating.

An id is the book's entry number (`D` for the definite table, `pNNN.k` for unnumbered
entries on page NNN). `@n=3` marks a concrete instance of an entry with a symbolic
exponent, used to test reduction formulas, whose general form stays unevaluated because
the book's right-hand side contains another integral.
"""

from __future__ import annotations

import pytest
from simplifying import simp

CASES = [
    # -- Basic table ---------------------------------------------------------------------
    ("p386.1", "INT(x^n, x)", "(x^(n + 1) - 1)/(n + 1)"),
    ("p386.2", "INT(1/x, x)", "LN(x)"),
    ("p386.3", "INT(#e^x, x)", "#e^x"),
    ("p386.4", "INT(a^x, x)", "(a^x - 1)/LN(a)"),
    ("p386.5", "INT(SIN(x), x)", "-COS(x)"),
    ("p386.6", "INT(COS(x), x)", "SIN(x)"),
    ("p386.7", "INT(TAN(x), x)", "-LN(COS(x))"),
    ("p386.8", "INT(COT(x), x)", "LN(SIN(x))"),
    ("p386.9", "INT(1/COS(x)^2, x)", "TAN(x)"),
    ("p386.10", "INT(1/SIN(x)^2, x)", "-COT(x)"),
    ("p386.11", "INT(SINH(x), x)", "#e^x/2 + #e^(-x)/2"),
    ("p386.12", "INT(COSH(x), x)", "#e^x/2 - #e^(-x)/2"),
    ("p386.13", "INT(TANH(x), x)", "LN(#e^x + #e^(-x)) - LN(2)"),
    ("p386.14", "INT(COTH(x), x)", "LN(#e^x - #e^(-x)) - LN(2)"),
    ("p386.15", "INT(1/COSH(x)^2, x)", "(#e^x - 1)*(#e^x + 1)/(#e^(2*x) + 1)"),
    ("p386.16", "INT(1/SINH(x)^2, x)", "-(#e^(2*x) + 1)/(#e^(2*x) - 1)"),
    ("p386.17", "INT(1/(a^2 + x^2), x)", "ATAN(x/a)/a"),
    ("p386.18", "INT(1/(a^2 - x^2), x)", "(LN(x + a) - LN(x - a))/(2*a)"),
    ("p386.19", "INT(1/(x^2 - a^2), x)", "(LN(x - a) - LN(x + a))/(2*a)"),
    ("p386.20", "INT(1/SQRT(a^2 - x^2), x)", "ATAN(x/SQRT(a^2 - x^2))"),
    ("p386.21", "INT(1/SQRT(a^2 + x^2), x)", "LN(SQRT(x^2 + a^2) + x)"),
    ("p386.22", "INT(1/SQRT(x^2 - a^2), x)", "LN(SQRT(x^2 - a^2) + x)"),
    # -- General rules of integration ----------------------------------------------------
    ("p387.1", "INT((x + 3)^2*(x^2 + 1), x)", "x^5/5 + 3*x^4/2 + 10*x^3/3 + 3*x^2 + 9*x"),
    ("p387.2", "INT(SIN(2*x)*COS(x), x)", "-2*COS(x)^3/3"),
    ("p387.3", "INT(SIN(a*x), x)", "(1 - COS(a*x))/a"),
    ("p387.4", "INT(#e^(a*x + b), x)", "(#e^(a*x + b) - #e^b)/a"),
    ("p387.5", "INT(1/(1 + (x + a)^2), x)", "ATAN(x + a)"),
    ("p387.6", "INT((2*x + 3)/(x^2 + 3*x - 5), x)", "LN(x^2 + 3*x - 5)"),
    # -- Real simple roots of the denominator --------------------------------------------
    ("p389.1", "INT(c/(x - alpha), x)", "c*LN(x - alpha)"),
    (
        "p389.2",
        "INT((2*x + 3)/(x^3 + x^2 - 2*x), x)",
        "-3*LN(x)/2 + 5*LN(x - 1)/3 - LN(x + 2)/6",
    ),
    # -- Real multiple roots of the denominator ------------------------------------------
    ("p389.3", "INT(c/(x - alpha)^k, x)", "c*((x - alpha)^(1 - k) - 1)/(1 - k)"),
    ("p389.4", "INT((x^3 + 1)/(x*(x - 1)^3), x)", "-LN(x) + 2*LN(x - 1) - x/(x - 1)^2"),
    # -- Simple complex roots of the denominator -----------------------------------------
    (
        "p390.1",
        "INT((c*x + d)/(x^2 + p*x + q), x)",
        "c*LN(x^2 + p*x + q)/2 + (2*d - c*p)*ATAN((2*x + p)/SQRT(4*q - p^2))/SQRT(4*q "
        "- p^2)",
    ),
    ("p390.2", "INT(4/(x^3 + 4*x), x)", "LN(x) - LN(x^2 + 4)/2"),
    # -- Multiple complex roots of the denominator ---------------------------------------
    (
        "p391.1",
        "INT(c/2*(2*x + p)/(x^2 + p*x + q)^m, x)",
        "c*((x^2 + p*x + q)^(1 - m) - 1)/(2*(1 - m))",
    ),
    (
        "p391.2@m=2",
        "INT(1/(x^2 + p*x + q)^2, x)",
        "4*ATAN((2*x + p)/SQRT(4*q - p^2))/(4*q - p^2)^(3/2) - (2*x + p)/((p^2 - "
        "4*q)*(x^2 + p*x + q))",
    ),
    (
        "p392.1",
        "INT((2*x^2 + 2*x + 13)/((x - 2)*(x^2 + 1)^2), x)",
        "-4*ATAN(x) - LN(x^2 + 1)/2 + LN(x - 2) + (3 - 4*x)/(2*(x^2 + 1))",
    ),
    ("p392.2", "INT(1/(x^2 + 1)^2, x)", "ATAN(x)/2 + x/(2*(x^2 + 1))"),
    # -- Ostrogradsky's method, worked example -------------------------------------------
    (
        "p394.1",
        "INT((x^4 + x^3 + 4*x^2 + 3*x + 2)/((x + 1)^2*(x^2 + 1)^2), x)",
        "3*ATAN(x)/4 - (x^2 - x + 4)/(4*(x + 1)*(x^2 + 1))",
    ),
    ("p394.2", "INT((x + 1)/((x + 1)*(x^2 + 1)), x)", "ATAN(x)"),
    # -- Binomial differentials, worked example ------------------------------------------
    (
        "p397.1",
        "INT((1 + x^(1/4))^(1/3)/SQRT(x), x)",
        "3*(4*x^(1/4) - 3)*(x^(1/4) + 1)^(4/3)/7",
    ),
    # -- Universal substitution, worked example ------------------------------------------
    (
        "p399.1",
        "INT((1 + SIN(x))/(SIN(x)*(1 + COS(x))), x)",
        "TAN(x/2)^2/4 + LN(TAN(x/2))/2 + TAN(x/2)",
    ),
    # -- Simplified methods --------------------------------------------------------------
    (
        "p400.1",
        "INT(SIN(x)^2*COS(x)^4, x)",
        "SIN(2*x)^3/48 - SIN(2*x)*COS(2*x)/32 + x/16",
    ),
    ("p400.2@n=3", "INT(TAN(x)^3, x)", "LN(COS(x)) + 1/(2*COS(x)^2)"),
    # -- Integrals with ax + b -----------------------------------------------------------
    (
        "4@n=3,m=2",
        "INT(x^2*(a*x + b)^3, x)",
        "a^3*x^6/6 + 3*a^2*b*x^5/5 + 3*a*b^2*x^4/4 + b^3*x^3/3",
    ),
    ("7", "INT(x/(a*x + b)^3, x)", "-(2*a*x + b)/(2*a^2*(a*x + b)^2)"),
    (
        "17",
        "INT(x^3/(a*x + b)^n, x)",
        "-(a*x + b)^(-n)*(x^4/(n - 4) + b*n*x^3/(a*(n^2 - 7*n + 12)) +"
        " 3*b^2*n*x^2/(a^2*(n^3 - 9*n^2 + 26*n - 24)) + 6*b^3*n*x/(a^3*(n^4 - 10*n^3 +"
        " 35*n^2 - 50*n + 24)) + 6*b^4/(a^4*(n^4 - 10*n^3 + 35*n^2 - 50*n + 24)))",
    ),
    ("19", "INT(1/(x*(a*x + b)^2), x)", "(LN(x) - LN(a*x + b))/b^2 + 1/(b*(a*x + b))"),
    (
        "28",
        "INT(1/(x^3*(a*x + b)^3), x)",
        "6*a^2*(LN(x) - LN(a*x + b))/b^5 + (12*a^3*x^3 + 18*a^2*b*x^2 + 4*a*b^2*x -"
        " b^3)/(2*b^4*x^2*(a*x + b)^2)",
    ),
    # -- Integrals with ax^2 + bx + c ----------------------------------------------------
    (
        "41",
        "INT(1/(a*x^2 + b*x + c)^2, x)",
        "(2*a*x + b)/((4*a*c - b^2)*(a*x^2 + b*x + c)) + 4*a*ATAN((2*a*x + b)/SQRT(4*a*c "
        "- b^2))/(4*a*c - b^2)^(3/2)",
    ),
    (
        "44",
        "INT(x/(a*x^2 + b*x + c), x)",
        "LN(a*x^2 + b*x + c)/(2*a) - b*ATAN((2*a*x + b)/SQRT(4*a*c - "
        "b^2))/(a*SQRT(4*a*c - b^2))",
    ),
    (
        "47",
        "INT(x^2/(a*x^2 + b*x + c), x)",
        "-b*LN(a*x^2 + b*x + c)/(2*a^2) + x/a - (2*a*c - b^2)*ATAN((2*a*x + "
        "b)/SQRT(4*a*c - b^2))/(a^2*SQRT(4*a*c - b^2))",
    ),
    # -- Integrals with a^2 ± x^2 --------------------------------------------------------
    ("62a", "INT(x/(a^2 + x^2)^2, x)", "-1/(2*(x^2 + a^2))"),
    (
        "68b@n=3",
        "INT(x^2/(a^2 - x^2)^(3 + 1), x)",
        "(LN(x - a) - LN(x + a))/(32*a^5) + x*(3*x^4 - 8*a^2*x^2 - 3*a^4)/(48*a^4*(x^2 "
        "- a^2)^3)",
    ),
    (
        "80b",
        "INT(1/(x^3*(a^2 - x^2)^2), x)",
        "(2*LN(x) - LN(x^2 - a^2))/a^6 + (a^2 - 2*x^2)/(2*a^4*x^2*(x^2 - a^2))",
    ),
    (
        "81b",
        "INT(1/(x^3*(a^2 - x^2)^3), x)",
        "-3*LN(x^2 - a^2)/(2*a^8) + 3*LN(x)/a^8 - (6*x^4 - 9*a^2*x^2"
        " + 2*a^4)/(4*a^6*x^2*(x^2 - a^2)^2)",
    ),
    # -- Integrals with a^3 ± x^3 --------------------------------------------------------
    (
        "83a",
        "INT(1/(a^3 + x^3), x)",
        "SQRT(3)*ATAN(SQRT(3)*(2*x - a)/(3*ABS(a)))/(3*a*ABS(a)) + (2*LN(x + a) - LN(x^2 - a*x"
        " + a^2))/(6*a^2)",
    ),
    ("88b", "INT(x^2/(a^3 - x^3)^2, x)", "1/(3*(a^3 - x^3))"),
    # -- Integrals with a^4 + x^4 --------------------------------------------------------
    (
        "97",
        "INT(1/(a^4 + x^4), x)",
        "-SQRT(2)*(2*ATAN(1 - SQRT(2)*x/a) - 2*ATAN(SQRT(2)*x/a + 1) + LN(x^2 - "
        "SQRT(2)*a*x + a^2) - LN(x^2 + SQRT(2)*a*x + a^2))/(8*a^3)",
    ),
    ("98", "INT(x/(a^4 + x^4), x)", "ATAN(x^2/a^2)/(2*a^2)"),
    # -- Integrals with a^4 - x^4 --------------------------------------------------------
    (
        "101",
        "INT(1/(a^4 - x^4), x)",
        "ABS(a)*ATAN(x/ABS(a))/(2*a^4) + (LN(x + a) - LN(x - a))/(4*a^3)",
    ),
    (
        "103",
        "INT(x^2/(a^4 - x^4), x)",
        "(LN(x + a) - LN(x - a))/(4*a) - ATAN(x/ABS(a))/(2*ABS(a))",
    ),
    # -- Integrals with sqrt(x) and a^2 ± b^2*x ------------------------------------------
    (
        "109a",
        "INT(SQRT(x)/(a^2 + b^2*x), x)",
        "2*SQRT(x)/b^2 - 2*a*ATAN(b*SQRT(x)/a)/b^3",
    ),
    (
        "111b",
        "INT(SQRT(x)/(a^2 - b^2*x)^2, x)",
        "(LN(b*SQRT(x) - a) - LN(b*SQRT(x) + a) - LN(-a) + LN(a))/(2*a*b^3) -"
        " SQRT(x)/(b^2*(b^2*x - a^2))",
    ),
    ("113a", "INT(1/((a^2 + b^2*x)*SQRT(x)), x)", "2*ATAN(b*SQRT(x)/a)/(a*b)"),
    # -- Other integrals with sqrt(x) ----------------------------------------------------
    (
        "118",
        "INT(1/((a^4 + x^2)*SQRT(x)), x)",
        "-SQRT(2)*(2*ATAN(1 - SQRT(2)*SQRT(x)/a) - 2*ATAN(SQRT(2)*SQRT(x)/a + 1) + "
        "LN(x - SQRT(2)*a*SQRT(x) + a^2) - LN(x + SQRT(2)*a*SQRT(x) + a^2))/(4*a^3)",
    ),
    (
        "119",
        "INT(SQRT(x)/(a^4 - x^2), x)",
        "-(2*ATAN(SQRT(x)/a) + LN(SQRT(x) - a) - LN(SQRT(x) + a))/(2*a)",
    ),
    # -- Integrals with sqrt(a*x + b) ----------------------------------------------------
    ("122", "INT(x*SQRT(a*x + b), x)", "2*(3*a*x - 2*b)*(a*x + b)^(3/2)/(15*a^2)"),
    ("124", "INT(1/SQRT(a*x + b), x)", "2*SQRT(a*x + b)/a"),
    ("132", "INT(SQRT(a*x + b)^3, x)", "2*(a*x + b)^(5/2)/(5*a)"),
    # -- Integrals with sqrt(a*x + b) and sqrt(f*x + g) ----------------------------------
    (
        "148",
        "INT(1/(SQRT(a*x + b)*SQRT(f*x + g)^3), x)",
        "2*SQRT(a*x + b)/((a*g - b*f)*SQRT(f*x + g))",
    ),
    (
        "152",
        "INT(SQRT(a*x + b)/(f*x + g), x)",
        "2*SQRT(a*x + b)/f - 2*SQRT(a*g - b*f)*ATAN(SQRT(f)*SQRT(a*x + b)/SQRT(a*g - "
        "b*f))/f^(3/2)",
    ),
    (
        "153@n=3",
        "INT((f*x + g)^3/SQRT(a*x + b), x)",
        "2*(5*a^3*f^3*x^3*SQRT(a*x + b) + 3*a^2*f^2*x^2*(7*a*g - 2*b*f)*SQRT(a*x + b) +"
        " a*f*x*(35*a^2*g^2 - 28*a*b*f*g + 8*b^2*f^2)*SQRT(a*x + b) + (35*a^3*g^3 -"
        " 70*a^2*b*f*g^2 + 56*a*b^2*f^2*g - 16*b^3*f^3)*SQRT(a*x + b) +"
        " SQRT(b)*(-35*a^3*g^3 + 70*a^2*b*f*g^2 - 56*a*b^2*f^2*g + 16*b^3*f^3))/(35*a^4)",
    ),
    # -- Integrals with sqrt(a^2 - x^2) --------------------------------------------------
    (
        "157",
        "INT(SQRT(a^2 - x^2), x)",
        "a^2*ATAN(x/SQRT(a^2 - x^2))/2 + x*SQRT(a^2 - x^2)/2",
    ),
    (
        "163",
        "INT(SQRT(a^2 - x^2)/x^3, x)",
        "-LN((SQRT(a^2 - x^2) - a)/x)/(2*a) - SQRT(a^2 - x^2)/(2*x^2)",
    ),
    ("167", "INT(x^3/SQRT(a^2 - x^2), x)", "-SQRT(a^2 - x^2)*(x^2 + 2*a^2)/3"),
    ("174", "INT(x^3*SQRT(a^2 - x^2)^3, x)", "-(5*x^2 + 2*a^2)*(a^2 - x^2)^(5/2)/35"),
    # -- Integrals with sqrt(x^2 + a^2) --------------------------------------------------
    (
        "185",
        "INT(SQRT(x^2 + a^2), x)",
        "a^2*LN(SQRT(x^2 + a^2) + x)/2 + x*SQRT(x^2 + a^2)/2",
    ),
    ("193", "INT(x/SQRT(x^2 + a^2), x)", "SQRT(x^2 + a^2)"),
    (
        "201",
        "INT(x^2*SQRT(x^2 + a^2)^3, x)",
        "-a^6*LN(SQRT(x^2 + a^2) + x)/16 + x^5*SQRT(x^2 + a^2)/6 + 7*a^2*x^3*SQRT(x^2 + "
        "a^2)/24 + a^4*x*SQRT(x^2 + a^2)/16",
    ),
    # -- Integrals with sqrt(x^2 - a^2) --------------------------------------------------
    (
        "213",
        "INT(SQRT(x^2 - a^2), x)",
        "x*SQRT(x^2 - a^2)/2 - a^2*LN(SQRT(x^2 - a^2) + x)/2",
    ),
    ("223", "INT(x^3/SQRT(x^2 - a^2), x)", "SQRT(x^2 - a^2)*(x^2 + 2*a^2)/3"),
    (
        "229",
        "INT(x^2*SQRT(x^2 - a^2)^3, x)",
        "a^6*LN(SQRT(x^2 - a^2) + x)/16 + x^5*SQRT(x^2 - a^2)/6 - 7*a^2*x^3*SQRT(x^2 - "
        "a^2)/24 + a^4*x*SQRT(x^2 - a^2)/16",
    ),
    # -- Integrals with sqrt(a*x^2 + b*x + c) --------------------------------------------
    (
        "241c",
        "INT(1/SQRT(a*x^2 + b*x + b^2/(4*a)), x)",
        "SQRT(1/a)*SIGN(2*a*x + b)*LN(2*a*x + b)",
    ),
    (
        "242",
        "INT(1/((a*x^2 + b*x + c)*SQRT(a*x^2 + b*x + c)), x)",
        "2*(2*a*x + b)/((4*a*c - b^2)*SQRT(a*x^2 + b*x + c))",
    ),
    (
        "258c",
        "INT(1/(x*SQRT(b^2/(4*c)*x^2 + b*x + c)), x)",
        "(LN(x) - LN(x + 2*c/b))*SQRT(1/c)*SIGN(b*x + 2*c)",
    ),
    (
        "265",
        "INT(x/SQRT(2*a*x - x^2), x)",
        "-a*ATAN((a - x)/SQRT(2*a*x - x^2)) - SQRT(2*a*x - x^2)",
    ),
    # -- Integrals with irrational expressions of other forms ----------------------------
    (
        "267a",
        "INT(1/((a*x^2 + b)*SQRT(f*x^2 + g)), x)",
        "ATAN(x*SQRT(a*g - b*f)/(SQRT(b)*SQRT(f*x^2 + g)))/(SQRT(b)*SQRT(a*g - b*f))",
    ),
    (
        "268",
        "INT((a*x + b)^(1/n), x)",
        "n*((a*x + b)^(1/n + 1) - b^(1/n + 1))/(a*(n + 1))",
    ),
    ("271", "INT(1/(x*SQRT(x^n - a^2)), x)", "2*ATAN(SQRT(x^n - a^2)/a)/(a*n)"),
    # -- Reduction formulas for binomial integrals ---------------------------------------
    (
        "273@n=3,m=2",
        "INT(x^2*(a*x^3 + b)^p, x)",
        "IF(a /= 0, IF(p /= -1, (a*x^3 + b)^(p + 1)/(p + 1), LN(a*x^3 + b))/(3*a), "
        "b^p*x^3/3)",
    ),
    # -- Integrals with sine -------------------------------------------------------------
    ("279", "INT(x*SIN(a*x), x)", "SIN(a*x)/a^2 - x*COS(a*x)/a"),
    ("283", "INT(SIN(a*x)/x, x)", "SI(a*x)"),
    (
        "299",
        "INT(1/(1 + SIN(a*x))^2, x)",
        "2/(3*a) - (SIN(a*x) + 2)*COS(a*x)/(3*a*(SIN(a*x) + 1)^2)",
    ),
    (
        "303",
        "INT(1/(1 + SIN(a*x)^2), x)",
        "SQRT(2)*(pi*FLOOR(a*x/pi + 1/2) + ATAN(SQRT(2)*TAN(a*x)))/(2*a)",
    ),
    (
        "309",
        "INT(1/(b + c*SIN(a*x))^2, x)",
        "(c*COS(a*x)/((b^2 - c^2)*(c*SIN(a*x) + b)) + 2*b*(pi*SIGN(b*(b^2 - "
        "c^2))*FLOOR(a*x/(2*pi) + 1/2) + ATAN((b*TAN(a*x/2) + c)/SQRT(b^2 - "
        "c^2)))/(b^2 - c^2)^(3/2))/a - c/(a*b*(b^2 - c^2)) - 2*b*ATAN(c/SQRT(b^2 - "
        "c^2))/(a*(b^2 - c^2)^(3/2))",
    ),
    # -- Integrals with cosine -----------------------------------------------------------
    ("322", "INT(COS(a*x)/x, x)", "CI(a*x)"),
    (
        "330",
        "INT(x/COS(a*x)^2, x)",
        "(LN(TAN(a*x/2) + 1) + LN(-COS(a*x) + SIN(a*x) - 1)"
        " + a*x*TAN(a*x) - LN(2))/a^2",
    ),
    ("336", "INT(COS(a*x)/(1 + COS(a*x)), x)", "x - TAN(a*x/2)/a"),
    ("341", "INT(1/(1 - COS(a*x))^2, x)", "-(COT(a*x/2)^2 + 3)*COT(a*x/2)/(6*a)"),
    (
        "352",
        "INT(1/(b^2 + c^2*COS(a*x)^2), x)",
        "(pi*FLOOR(a*x/pi + 1/2) + ATAN(ABS(b)*TAN(a*x)/SQRT(b^2 + c^2)))/(a*SQRT(b^2"
        " + c^2)*ABS(b))",
    ),
    # -- Integrals with sine and cosine --------------------------------------------------
    ("381", "INT(COS(a*x)/SIN(a*x)^2, x)", "-1/(a*SIN(a*x))"),
    (
        "395b",
        "INT(COS(a*x)/(SIN(a*x)*(1 - SIN(a*x))), x)",
        "LN(SIN(a*x)/(1 - SIN(a*x)))/a",
    ),
    ("401a", "INT(1/(1 + COS(a*x) + SIN(a*x)), x)", "LN(TAN(a*x/2) + 1)/a"),
    (
        "403",
        "INT(SIN(a*x)/(b + c*COS(a*x)), x)",
        "(LN(b + c) - LN(c*COS(a*x) + b))/(a*c)",
    ),
    (
        "407",
        "INT(1/(b^2*COS(a*x)^2 - c^2*SIN(a*x)^2), x)",
        "LN((b*COS(a*x) + c*SIN(a*x))/(b*COS(a*x) - c*SIN(a*x)))/(2*a*b*c)",
    ),
    # -- Integrals with tangent ----------------------------------------------------------
    ("416a", "INT(1/(TAN(a*x) + 1), x)", "LN(COS(a*x) + SIN(a*x))/(2*a) + x/2"),
    ("417b", "INT(TAN(a*x)/(TAN(a*x) - 1), x)", "LN(COS(a*x) - SIN(a*x))/(2*a) + x/2"),
    # -- Integrals with cotangent --------------------------------------------------------
    ("419", "INT(COT(a*x)^2, x)", "-COT(a*x)/a - x"),
    ("425b", "INT(1/(1 - COT(a*x)), x)", "LN(COS(a*x) - SIN(a*x))/(2*a) + x/2"),
    # -- Integrals of hyperbolic functions -----------------------------------------------
    ("426", "INT(SINH(a*x), x)", "(#e^(a*x) + #e^(-a*x) - 2)/(2*a)"),
    ("437", "INT(COTH(a*x), x)", "(LN(#e^(a*x) - #e^(-a*x)) - LN(2))/a"),
    (
        "442",
        "INT(COSH(a*x)*SINH(b*x), x)",
        "(#e^(x*(a + b)) + #e^(-x*(a + b)))/(4*(a + b)) - (#e^(x*(b - a)) + #e^(x*(a -"
        " b)))/(4*(a - b))",
    ),
    # -- Integrals of exponential functions ----------------------------------------------
    ("448", "INT(x*#e^(a*x), x)", "(#e^(a*x)*(a*x - 1) + 1)/a^2"),
    ("453", "INT(1/(1 + #e^(a*x)), x)", "LN(2/(#e^(a*x) + 1))/a + x"),
    ("457", "INT(x*#e^(a*x)/(1 + a*x)^2, x)", "#e^(a*x)/(a^2*(a*x + 1))"),
    # -- Integrals of logarithmic functions ----------------------------------------------
    ("466", "INT(LN(x)^2, x)", "x*LN(x)^2 - 2*x*LN(x) + 2*x"),
    (
        "471",
        "INT(x^m*LN(x), x)",
        "x^(m + 1)*LN(x)/(m + 1) - x^(m + 1)/(m^2 + 2*m + 1) + 1/(m + 1)^2",
    ),
    (
        "472@n=3,m=2",
        "INT(x^2*LN(x)^3, x)",
        "x^3*LN(x)^3/3 - x^3*LN(x)^2/3 + 2*x^3*LN(x)/9 - 2*x^3/27",
    ),
    ("478", "INT(1/(x*LN(x)), x)", "LN(LN(x))"),
    # -- Integrals of inverse trigonometric functions ------------------------------------
    (
        "492",
        "INT(ASIN(x/a)/x^2, x)",
        "LN(SQRT(a^2 - x^2)/(x*ABS(a)) - 1/x)/a - ASIN(x/a)/x",
    ),
    (
        "494",
        "INT(x*ACOS(x/a), x)",
        "x^2*ACOS(x/a)/2 - (x*SQRT(a^2 - x^2) + #i*a^2*LN(-2*x/a^2 + "
        "2*#i*SQRT(a^2 - x^2)/a^2))*SIGN(a)/4",
    ),
    (
        "499",
        "INT(x*ATAN(x/a), x)",
        "x^2*ATAN(x/a)/2 + a^2*ATAN(x/a)/2 - a*x/2",
    ),
    ("505", "INT(ACOT(x/a), x)", "-x*ATAN(x/a) + a*LN(x^2 + a^2)/2 + pi*x/2"),
    # -- Integrals of inverse hyperbolic (area) functions --------------------------------
    (
        "512",
        "INT(ASINH(x/a), x)",
        "x*LN(SQRT(x^2 + a^2)/ABS(a) + x/a) - SQRT(x^2 + a^2)*SIGN(a)",
    ),
    ("515", "INT(ACOTH(x/a), x)", "x*LN((x + a)/(x - a))/2 + a*LN(x^2 - a^2)/2"),
    # -- Substitution rule ---------------------------------------------------------------
    (
        "p454.1",
        "INT(SQRT(a^2 - x^2), x, 0, a)",
        "pi*a*ABS(a)/4",
    ),
    ("p454.2", "INT(COS(z), z, 0, pi)", "0"),
    # -- Integration by parts ------------------------------------------------------------
    ("p454.3", "INT(x*#e^x, x, 0, 1)", "1"),
    # -- Differentiation under the integral sign -----------------------------------------
    ("p455.1", "INT((x - 1)/LN(x), x, 0, 1)", "LN(2)"),
    ("p455.3", "INT(x^t, x, 0, 1)", "IF(t > -1, 1/(t + 1), inf)"),
    ("p455.4", "INT(1/(s + 1), s, 0, t)", "IF(t < -1, ?, LN(t + 1))"),
    # -- Integration by series expansion -------------------------------------------------
    ("p456.1", "INT(#e^(-x^2), x)", "SQRT(pi)*ERF(x)/2"),
    ("p456.2", "INT(#e^(-x^2), x, 0, 1/2)", "SQRT(pi)*ERF(1/2)/2"),
    # -- Applications of definite integrals: general principle ---------------------------
    ("p460.1", "INT(s*h^2/c^2, h, 0, c)", "c*s/3"),
    # -- Improper integrals with infinite limits -----------------------------------------
    ("p466.1", "INT(1/x, x, 1, inf)", "inf"),
    ("p466.2", "INT(1/x^2, x, 2, inf)", "1/2"),
    ("p466.3", "INT(1/(1 + x^2), x, -inf, inf)", "pi"),
    ("p468.2", "INT(x^(3/2)/(1 + x^2), x, 0, inf)", "inf"),
    # -- Improper integrals of unbounded functions ---------------------------------------
    ("p470.1", "INT(1/SQRT(x), x, 0, b)", "2*SQRT(b)"),
    ("p470.2", "INT(TAN(x), x, 0, pi/2)", "inf"),
    ("p471.1", "INT(2*x/(x^2 - 1), x, -2, 2)", "?"),
    # -- Integrals depending on a parameter ----------------------------------------------
    ("p472.1", "INT(x^(y - 1)*#e^(-x), x, 0, inf)", "IF(y > 0, (y - 1)!, inf)"),
    ("p472.2", "DIF(INT(ATAN(x/y), x, 0, 1), y)", "LN(y^2/(y^2 + 1))/2"),
    ("p472.3", "INT(x/(x^2 + y^2), x, 0, 1)", "LN(1/y^2 + 1)/2"),
    ("p473.1", "INT(ATAN(x/y), x, 0, 1)", "ATAN(1/y) + y*LN(y^2/(y^2 + 1))/2"),
    # -- Integration under the integral sign ---------------------------------------------
    (
        "p473.3",
        "INT(1/(1 + y), y, a, b)",
        "IF(a < -1, IF(b <= -1, LN(b + 1) - LN(a + 1), ?), IF(a = -1, IF(b = -1, 0, "
        "inf), IF(b < -1, ?, LN(b + 1) - LN(a + 1))))",
    ),
    ("p473.4", "INT(x^y, y, a, b)", "IF(x > 0 AND x /= 1, (x^b - x^a)/LN(x), b - a)"),
    ("p474.1", "INT((y^2 - x^2)/(x^2 + y^2)^2, x, 0, 1)", "1/(y^2 + 1)"),
    ("p474.2", "INT(1/(1 + y^2), y, 0, 1)", "pi/4"),
    ("p474.3", "INT((y^2 - x^2)/(x^2 + y^2)^2, y, 0, 1)", "-1/(x^2 + 1)"),
    ("p474.4", "INT(-1/(x^2 + 1), x, 0, 1)", "-pi/4"),
    ("p474.5", "INT(INT((y^2 - x^2)/(x^2 + y^2)^2, x, 0, 1), y, 0, 1)", "pi/4"),
    ("p474.6", "INT(INT((y^2 - x^2)/(x^2 + y^2)^2, y, 0, 1), x, 0, 1)", "-pi/4"),
    # -- Exponential functions -----------------------------------------------------------
    ("D1a@n=3", "INT(x^3*#e^(-a*x), x, 0, inf)", "IF(a > 0, 6/a^4, inf)"),
    ("D2a@n=3", "INT(x^3*#e^(-a*x^2), x, 0, inf)", "IF(a > 0, 1/(2*a^2), inf)"),
    ("D3", "INT(#e^(-a^2*x^2), x, 0, inf)", "SQRT(pi)/(2*ABS(a))"),
    ("D4", "INT(x^2*#e^(-a^2*x^2), x, 0, inf)", "SQRT(pi)*ABS(a)/(4*a^4)"),
    ("D9", "INT(#e^(-x)*LN(x), x, 0, inf)", "-euler_gamma"),
    # -- Trigonometric functions ---------------------------------------------------------
    ("D11a", "INT(SIN(a*x)/x, x, 0, inf)", "pi*SIGN(a)/2"),
    ("D12", "INT(COS(a*x)/x, x, 0, alpha)", "IF(alpha = 0, 0, inf)"),
    ("D16a", "INT(SIN(x)/SQRT(x), x, 0, inf)", "SQRT(2)*SQRT(pi)/2"),
    ("D16b", "INT(COS(x)/SQRT(x), x, 0, inf)", "SQRT(2)*SQRT(pi)/2"),
    (
        "D18",
        "INT(COS(a*x)/(1 + x^2), x, 0, inf)",
        "pi*(#e^a - #e^ABS(a) + #e^(-ABS(a)) + #e^(-a))/4",
    ),
    ("D19", "INT(SIN(a*x)^2/x^2, x, 0, inf)", "pi*ABS(a)/2"),
    ("D20a", "INT(SIN(x^2), x, -inf, inf)", "SQRT(2)*SQRT(pi)/2"),
    ("D20b", "INT(COS(x^2), x, -inf, inf)", "SQRT(2)*SQRT(pi)/2"),
    # -- Logarithmic functions -----------------------------------------------------------
    ("D27", "INT(LN(x)/(x - 1), x, 0, 1)", "pi^2/6"),
    ("D34", "INT(SIN(x)*LN(SIN(x)), x, 0, pi/2)", "LN(2) - 1"),
    ("D37", "INT(LN(TAN(x)), x, 0, pi/2)", "0"),
    # -- Algebraic functions -------------------------------------------------------------
    (
        "D44",
        "INT(1/(1 + 2*x*COS(a) + x^2), x, 0, 1)",
        "(ATAN((COS(a) + 1)/ABS(SIN(a))) - ASIN(COS(a)))/ABS(SIN(a))",
    ),
    (
        "D45",
        "INT(1/(1 + 2*x*COS(a) + x^2), x, 0, inf)",
        "(pi - 2*ASIN(COS(a)))/(2*ABS(SIN(a)))",
    ),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [pytest.param(text, expected, id=id_) for id_, text, expected in CASES],
)
def test_bronstein_integral(text, expected):
    assert simp(text) == expected
