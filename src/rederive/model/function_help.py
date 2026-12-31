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
    "SIGN": "z/ABS(z) for nonzero z, ±1 for scalar zero",
    "STEP": "0 below zero, 1 above, 0 or 1 at zero",
    "CHI_SQUARE": "cumulative chi-square probability",
    "NORMAL": "normal probability up to z, mean m and standard deviation s",
    "STUDENT": "cumulative Student's t probability",
    "F_DISTRIBUTION": "upper-tail probability for the F distribution",
    "BINOMIAL_DISTRIBUTION": "probability of at most k successes in n trials",
    "POISSON_DISTRIBUTION": "probability of at most k events with mean t",
    "HYPERGEOMETRIC_DISTRIBUTION": (
        "chance of ≤ k marked in n draws from j items, m marked"
    ),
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
    "LHS": "left side of a relation",
    "RHS": "right side of a relation",
    "INT": "definite or indefinite integral",
    "INT_PARTS": "integrate u v by parts, differentiating u",
    "INT_SUBST": "integrate y using u(x), then substitute back",
    "PRODUCT": "product over an index range, vector or set",
    "GRAD": "gradient",
    "DIV": "divergence",
    "CURL": "curl of a vector field",
    "LAPLACIAN": "Laplacian",
    "ROW_REDUCE": "reduced row echelon form of m, augmented by b if given",
    "DET": "matrix determinant",
    "TRACE": "sum of the diagonal entries",
    "RANK": "matrix rank",
    "ITERATES": "vector of a followed by n iterates of u in x",
    "DELETE": "drop the entry at n or all entries indexed by vector n",
    "EVERY": "whether a test holds for every element",
    "SOME": "whether a test holds for at least one element",
    "IDENTICAL?": "whether u and v simplify to the same expression",
    "INTEGER?": "whether u simplifies to an integer",
    "RATIONAL?": "a rational number",
    "EVEN?": "an even integer",
    "ODD?": "an odd integer",
    "NUMBER?": "whether u simplifies to a + b #i with rational a and b",
    "VARIABLE?": "whether u simplifies to a variable or a string",
    "SUM?": "symbolic sum or difference after simplification",
    "PRODUCT?": "symbolic product, quotient or negation after simplification",
    "POWER?": "symbolic power with a numeric exponent after simplification",
    "VECTOR?": "a vector",
    "MATRIX?": "a vector of rows of equal length",
    "SET?": "an explicit set",
    "LOGICAL?": "whether u simplifies to true or false",
    "INTEGER_TYPE?": "integer for all allowed values",
    "NUMBER_TYPE?": "whether u is numeric for all allowed values",
    "REAL_TYPE?": "real for all allowed values",
    "GCD": "greatest common divisor",
    "LCM": "least common multiple",
    "NEXT_PRIME": "first prime above n",
    "PREVIOUS_PRIME": "last prime below n",
    "PRIMEPI": "count primes ≤ x, restricted to a, a+d, … for d > 1",
    "PRIMITIVE_ROOT": "first primitive root modulo n starting at a, or ? if none",
    "STIRLING": "second kind for n,k ≥ 0, unsigned first at (−k,−n) for n,k ≤ 0",
    "AVERAGE": "arithmetic mean",
    "RMS": "root mean square",
    "VARIANCE": "sample variance",
    "STDEV": "sample standard deviation",
    "RANDOM": "integer in [0,n) for n > 1, fraction for 1, reseed for n ≤ 0",
    "RANDOM_VECTOR": "n randomly signed RANDOM(s) values",
    "RANDOM_MATRIX": "m by n matrix of randomly signed RANDOM(s) values",
    "RANDOM_POLY": "monic polynomial of degree d with lower coefficients ±RANDOM(s)",
    "ERF": "error function",
    "ERFC": "complementary error function",
    "GAMMA": "gamma function",
    "DIGAMMA": "logarithmic derivative of the gamma function",
    "SI": "sine integral",
    "CI": "cosine integral",
    "SINH_INT": "hyperbolic sine integral",
    "COSH_INT": "hyperbolic cosine integral",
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
    "CHEBYSHEV_T_SERIES": "Chebyshev terms through k of the order n Taylor polynomial",
    "REMOVE_ELEMENTS": "remove every occurrence of w or of each element of w",
    "APPEND_COLUMNS": "join matrices side by side, concatenate vectors if no matrix",
    "PARA_CURVATURE": "signed curvature of y as a function of x at t",
    "POLAR_CURVATURE": "signed curvature of y as a function of x at θ",
    "IMP_CURVATURE": "signed curvature of y as a function of x on u = 0",
    "AREA_INERTIA": "inertia tensor per unit mass about the origin",
    "VOLUME_INERTIA": "inertia tensor per unit mass about the origin",
    "SPHERICAL_VOLUME": "volume with θ polar, φ azimuthal",
    "VOLUME_OF_REVOLUTION": "volume of revolution about the x-axis",
    "VOLUMEY_OF_REVOLUTION": "volume of revolution about the y-axis",
    "AREA_OF_REVOLUTION": "surface area of revolution about the x-axis",
    "AREAY_OF_REVOLUTION": "surface area of revolution about the y-axis",
    "DIF_DATA": "first derivative from tabulated data",
    "DIF2_DATA": "second derivative from tabulated data",
    "DIF_DATA_AUX": "first derivative estimate from offsets v and w",
    "DIF2_DATA_AUX": "second derivative estimate from offsets v and w",
    "SMOOTH_COLUMN": "three-point moving average down a matrix column",
    "DSOLVE2": "general solution of y″ + p y′ + q y = r",
    "DSOLVE2_IV": "initial-value solution of y″ + p y′ + q y = r",
    "DSOLVE2_BV": "boundary-value solution of y″ + p y′ + q y = r",
    "INTF_AUX": "initial-value solution using integrating factor μ",
    "INTF_GEN_AUX": "potential for μ p dx + μ q dy",
    "INTF_HLP": "try integrating factor μ(x) with initial data",
    "INTF_GEN_HLP": "try integrating factor μ(x) for a general solution",
    "LIN_FRAC_AUX": "shift to (a, b) and solve with y(x0) = y0",
    "LIN_FRAC_AUX_GEN": "shift to (a, b) and solve with constant c",
    "GEN_HOM_AUX": "solve via y x^k with y(x0) = y0 if k is constant",
    "GEN_HOM_AUX_GEN": "general solution via y x^k if k is constant",
    "SEP_HELP": "solve from separated factors s with y(x0) = y0",
    "SEP_GEN_HELP": "solve from separated factors s with constant c",
    "LIN2_HOM_AUX": "basis for y″ = d y with nonzero d",
    "LIN2_AUX": "build a basis for constant d and solve using c",
    "LIN2_AUX2": "combine basis h using c and add a particular solution",
    "LIN2_IV_AUX": "fit value and slope if d is constant",
    "LIN2_BV_AUX": "fit two boundary values if d is constant",
    "LIN2_IV_AUX2": "fit value and slope using basis h and forcing r",
    "LIN2_BV_AUX2": "fit both endpoints using basis h and forcing r",
    "LIN2_IV_AUX3": "adjust u using h to fit value and slope",
    "LIN2_BV_AUX3": "adjust u using h to fit both endpoints",
    "EXACT2_AUX1": "complete the first integral from s and q",
    "EXACT2_AUX2": "term independent of v in the first integral",
    "RK_AUX1": "RK4 increment starting at the first midpoint stage",
    "RK_AUX2": "RK4 increment starting at the second midpoint stage",
    "LIN2_CCF_BV": "second-order linear recurrence with two boundary values",
    "SPHERE": "sphere point at azimuth θ and polar angle φ",
    "CONE": "point at angle θ, height z and radius z SIN(α)",
    "ISOMETRICS": "isometric projection of a grid on surface v",
    "GRID_LINES": "grid segments on three coordinate planes",
    "GRID_POINTS": "grid points on three coordinate planes",
    "BESSEL_J": "Bessel function of the first kind",
    "BESSEL_Y": "Bessel function of the second kind",
    "BESSEL_I": "modified Bessel function of the first kind",
    "BESSEL_K": "modified Bessel function of the second kind",
    "SPHERICAL_BESSEL_J": "spherical Bessel function of the first kind",
    "SPHERICAL_BESSEL_Y": "spherical Bessel function of the second kind",
    "BESSEL_J_LIST": "Bessel J estimates for orders 0 to n, then 0",
    "SPHERICAL_BESSEL_J_LIST": "spherical j estimates for orders 0 to n, then 0",
    "BESSEL_J1": "unnormalized Bessel J values by backward recurrence",
    "SPHERICAL_BESSEL_J1": "unnormalized spherical j by backward recurrence",
    "BESSEL_J2": "normalize Bessel J values using even orders",
    "SPHERICAL_BESSEL_J2": "normalize spherical j using a weighted sum of squares",
    "ELLIPTIC_F": "elliptic integral of the first kind",
    "ELLIPTIC_E": "elliptic integral of the second kind",
    "KI": "estimate of the complete elliptic integral K by n AGM steps",
    "JACOBI_AM": "Jacobi amplitude estimate by n iterations",
    "JACOBI_AUX": "[Jacobi amplitude estimate, final index] from A",
    "EIF_AUX5": "Carlson RF correction terms from deviations v",
    "EIF_AUX6": "Carlson RF estimate from corrections v and mean a",
    "EIF_AUX9": "corrected Carlson RF estimate after n duplications",
    "FRESNEL_SIN": "Fresnel sine integral",
    "FRESNEL_COS": "Fresnel cosine integral",
    "CHEBYCHEV_T": "Chebyshev polynomial of the first kind",
    "CHEBYCHEV_U": "Chebyshev polynomial of the second kind",
    "HERMITE_H": "physicists' Hermite polynomial",
    "HERMITE_HE": "probabilists' Hermite polynomial",
    "LAGUERRE_L": "Laguerre polynomial",
    "GENERALIZED_LAGUERRE": "generalized Laguerre polynomial",
    "HERMITE_H_LIST": "physicists' Hermite polynomials from degree 0",
    "HERMITE_HE_LIST": "probabilists' Hermite polynomials from degree 0",
    "LAGUERRE_L_LIST": "ordinary Laguerre polynomials from degree 0",
    "GENERALIZED_LAGUERRE_LIST": "generalized Laguerre polynomials from degree 0",
    "INCOMPLETE_BETA": "regularized incomplete beta function",
    "INCOMPLETE_GAMMA": "regularized lower incomplete gamma function",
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

for _name, _equation in (
    ("DSOLVE1", "p dx + q dy = 0"),
    ("LINEAR1", "y′ + p(x)y = q(x)"),
    ("BERNOULLI_ODE", "y′ + p(x)y = q(x)y^k"),
    ("SEPARABLE", "y′ = p(x)q(y)"),
    ("SEP", "p dx + q dy = 0 by separation"),
    ("EXACT", "exact p dx + q dy = 0"),
    ("INTEGRATING_FACTOR", "p dx + q dy = 0 via μ(x) or μ(y)"),
    ("HOMOGENEOUS", "y′ = r depending only on y/x"),
    ("GEN_HOM", "y′ = r by separation using y x^k"),
    ("FUN_LIN_CCF", "y′ = r depending on px + qy + k"),
    ("LIN_FRAC", "y′ = r depending on (ax+by+d)/(px+qy+k)"),
    ("ALMOST_LIN", "r y′ + p(x)b(y) = q(x) via b(y)"),
):
    _BRIEF[_name] = f"initial-value solution of {_equation}"
    _BRIEF[_name + "_GEN"] = f"general solution of {_equation}"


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
