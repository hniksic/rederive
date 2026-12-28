"""Parameter names and short descriptions for the Author completion list."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FunctionHelp:
    """What goes between the parentheses and beside the call in the list."""

    parameters: str
    description: str


#: The help lists the trigonometric functions by name alone and writes RETURN
#: without parentheses.
_PARAMETERS = {"RETURN": "u"}

#: Most functions can use the first clause of their help row in the completion
#: list. Give separate meanings where the table groups functions together or
#: a description needs the argument list or a previous row to make sense.
_BRIEF = {
    "EXP": "exponential function",
    "LN": "natural logarithm",
    "SQRT": "square root",
    "LOG": "natural logarithm or logarithm to a given base",
    "CHI_SQUARE": "cumulative chi-square probability",
    "NORMAL": "cumulative normal probability",
    "STUDENT": "cumulative Student's t probability",
    "F_DISTRIBUTION": "upper-tail probability for the F distribution",
    "BINOMIAL_DISTRIBUTION": "probability of at most k successes in n trials",
    "POISSON_DISTRIBUTION": "probability of at most k events with mean t",
    "HYPERGEOMETRIC_DISTRIBUTION": "probability of at most k marked items in n draws",
    "MAX": "largest value",
    "MIN": "smallest value",
    "MODS": "remainder symmetric about zero",
    "RE": "real part",
    "IM": "imaginary part",
    "CONJ": "complex conjugate",
    "NUMERATOR": "top of a fraction",
    "DENOMINATOR": "bottom of a fraction",
    "POLY_MOD": "reduce polynomial coefficients modulo m",
    "POLY_MODS": "reduce polynomial coefficients symmetrically modulo m",
    "NSOLVE": "numerical solutions as equations",
    "NSOLUTIONS": "numerical solution values",
    "SOLUTIONS": "solution values as a vector or matrix",
    "ROOT_OF": "root number n of p in t, starting at 0, real roots first",
    "EXPAND": "expand products, powers or partial fractions",
    "LHS": "left side of a relation",
    "RHS": "right side of a relation",
    "INT": "definite or indefinite integral",
    "INT_PARTS": "integration by parts",
    "INT_SUBST": "integration by substitution",
    "PRODUCT": "product over an index range, vector or set",
    "GRAD": "gradient",
    "DIV": "divergence",
    "CURL": "curl of a vector field",
    "LAPLACIAN": "Laplacian",
    "DET": "matrix determinant",
    "TRACE": "sum of the diagonal entries",
    "RANK": "matrix rank",
    "EVERY": "whether a test holds for every element",
    "SOME": "whether a test holds for at least one element",
    "INTEGER?": "an integer",
    "RATIONAL?": "a rational number",
    "EVEN?": "an even integer",
    "ODD?": "an odd integer",
    "VARIABLE?": "a variable",
    "STRING?": "a string",
    "SUM?": "a sum",
    "PRODUCT?": "a product or quotient",
    "VECTOR?": "a vector",
    "MATRIX?": "a vector of rows of equal length",
    "SET?": "an explicit set",
    "LOGICAL?": "true or false",
    "INTEGER_TYPE?": "integer for all allowed values",
    "REAL_TYPE?": "real for all allowed values",
    "GCD": "greatest common divisor",
    "LCM": "least common multiple",
    "NEXT_PRIME": "first prime above n",
    "PREVIOUS_PRIME": "last prime below n",
    "COMB": "combinations of n things taken k at a time",
    "PERM": "permutations of n things taken k at a time",
    "AVERAGE": "arithmetic mean",
    "RMS": "root mean square",
    "VARIANCE": "sample variance",
    "STDEV": "sample standard deviation",
    "ERF": "error function",
    "ERFC": "complementary error function",
    "GAMMA": "gamma function",
    "DIGAMMA": "logarithmic derivative of the gamma function",
    "SI": "sine integral",
    "CI": "cosine integral",
    "SINH_INT": "hyperbolic sine integral",
    "COSH_INT": "hyperbolic cosine integral",
    "U_LUCAS": "Lucas sequence starting with 0 and 1",
    "V_LUCAS": "Lucas sequence starting with 2 and p",
    "U_MOD": "nth term of U_LUCAS modulo m",
    "V_MOD": "nth term of V_LUCAS modulo m",
    "BERNOULLI": "nth Bernoulli number",
    "BERNOULLI_POLY": "nth Bernoulli polynomial",
    "EULER": "nth Euler number",
    "EULER_POLY": "nth Euler polynomial",
    "TRIANGULAR": "nth triangular number",
    "TETRAHEDRAL": "nth tetrahedral number",
    "PENTATOPE": "nth four-dimensional simplex number",
    "HEX": "centered hexagonal number",
    "STAR": "star number",
    "VOLUME_OF_REVOLUTION": "volume of revolution about the x-axis",
    "VOLUMEY_OF_REVOLUTION": "volume of revolution about the y-axis",
    "AREA_OF_REVOLUTION": "surface area of revolution about the x-axis",
    "AREAY_OF_REVOLUTION": "surface area of revolution about the y-axis",
    "DIF_DATA": "first derivative from tabulated data",
    "DIF2_DATA": "second derivative from tabulated data",
    "SMOOTH_COLUMN": "three-point moving average down a matrix column",
    "LIN2_CCF_BV": "second-order linear recurrence with two boundary values",
    "GRID_LINES": "grid segments on three coordinate planes",
    "GRID_POINTS": "grid points on three coordinate planes",
    "BESSEL_J": "Bessel function of the first kind",
    "BESSEL_Y": "Bessel function of the second kind",
    "BESSEL_I": "modified Bessel function of the first kind",
    "BESSEL_K": "modified Bessel function of the second kind",
    "SPHERICAL_BESSEL_J": "spherical Bessel function of the first kind",
    "SPHERICAL_BESSEL_Y": "spherical Bessel function of the second kind",
    "ELLIPTIC_F": "elliptic integral of the first kind",
    "ELLIPTIC_E": "elliptic integral of the second kind",
    "FRESNEL_SIN": "Fresnel sine integral",
    "FRESNEL_COS": "Fresnel cosine integral",
    "CHEBYCHEV_T": "Chebyshev polynomial of the first kind",
    "CHEBYCHEV_U": "Chebyshev polynomial of the second kind",
    "HERMITE_H": "physicists' Hermite polynomial",
    "HERMITE_HE": "probabilists' Hermite polynomial",
    "LAGUERRE_L": "Laguerre polynomial",
    "GENERALIZED_LAGUERRE": "generalized Laguerre polynomial",
    "INCOMPLETE_BETA": "regularized incomplete beta function",
    "INCOMPLETE_GAMMA": "regularized lower incomplete gamma function",
    "INCOMPLETE_GAMMA_SERIES": "series for the regularized lower incomplete gamma",
}
for _name, _meaning in (
    ("SIN", "sine"),
    ("COS", "cosine"),
    ("TAN", "tangent"),
    ("COT", "cotangent"),
    ("SEC", "secant"),
    ("CSC", "cosecant"),
):
    _BRIEF[_name] = _meaning
    _BRIEF["A" + _name] = f"inverse {_meaning} in radians"
    _BRIEF["ARC" + _name] = f"inverse {_meaning} in degrees"
    _BRIEF[_name + "H"] = f"hyperbolic {_meaning}"
    _BRIEF["A" + _name + "H"] = f"inverse hyperbolic {_meaning}"
    for _form in (_name, "A" + _name, "ARC" + _name, _name + "H", "A" + _name + "H"):
        _PARAMETERS[_form] = "z"

for _prefix, _curve in (
    ("POLAR", "a polar"),
    ("PARA", "a parametric"),
    ("IMP", "an implicit"),
):
    _BRIEF[_prefix + "_TANGENT"] = f"tangent line to {_curve} curve"
    _BRIEF[_prefix + "_PERPENDICULAR"] = f"normal line to {_curve} curve"

for _axis in "XYZ":
    _BRIEF["ROTATE_" + _axis] = f"rotation matrix about the {_axis.lower()}-axis"


def for_row(name: str, spans: tuple[str, ...], meaning: str) -> FunctionHelp:
    """One example call for `name` from its help row.

    Where several forms are listed, prefer the fuller one so the description
    can refer to all its parameters. A row can list other functions too.
    """
    calls = (
        span[len(name) + 1 : -1]
        for span in spans
        if span.startswith(name + "(") and span.endswith(")")
    )
    parameters = max(calls, key=len, default=_PARAMETERS.get(name, ""))
    # A full stop before the next sentence ends the description. The dots
    # in an example like "a, u(a), u(u(a)), ... as a vector" belong to it.
    brief = _BRIEF.get(name)
    if brief is None:
        brief = re.split(r"; |(?<!\.)\. (?=[A-Z])|, e\.g\. ", meaning, maxsplit=1)[0]
    return FunctionHelp(parameters, brief)
