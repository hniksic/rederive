"""The sign of an expression, by proof.

Whether an expression is positive is asked everywhere: by the rules that take a factor
out of a root or a logarithm, by the evaluation of `SIGN` and `ABS`, by sympy itself as
it builds a root. Here is the one answer. `signs` gives the signs an expression may take,
of -1, 0 and 1; `positive`, `negative`, `nonnegative`, `nonpositive` and `nonzero` read
it. What is not proved is possible, so an expression nothing is known of may take all
three, and a question about it is answered no.

The proofs, each where it applies:

* A number, by an enclosure that shows it above or below zero (see
  `enclosure.proved_sign`), or the range of the error function (see `_number_signs`).
  Sympy may have decided a number's sign by numeric evaluation while building it.
  A direct query here uses only the proof, even where that leaves the sign unknown.
* A polynomial of degree two with rational coefficients, by completing squares (see
  `_quadratic_signs`): `x^2 + x*y + y^2 + 1` is positive, `x^2 + x*y + y^2` nonnegative.
* One of higher degree, by its square-free factors (see `_factored_signs`): one of even
  multiplicity never makes the product change sign, and a polynomial in one variable has
  no factor that does where `count_roots` finds no real root in them: `x^4 + x + 1` is
  positive, `x^4 - 2*x^2*y^2 + y^4` nonnegative.
* A sum whose numbers add up to one sign and whose other terms, taken together, never
  have the opposite one (see `_offset_signs`): `ERF(q)^2 + SQRT(5) - 2` is positive.
* A sum in which a square root outweighs the rest (see `_radical_signs`):
  `2*SQRT(q^2 + 1) - q - 1` is positive.
* The values the expression takes, by interval arithmetic (see `ranges`): `1 + COS(x)`
  is nonnegative and `2 + SIN(x)` positive.

A variable is taken at every value its assumptions allow; a declared interval is not
seen here, and a question that needs one is asked of `intervals`.

Sympy asks the same of a sum through the handlers that `to_sympy` installs, which call
`sum_signs`, so that `is_positive` of a sum rests on these proofs too. Sympy remembers an
undecided answer with the expression, so they use nothing but the expression, and every
cap is a function of the expression alone.

The proof by ranges alone is kept from sympy, and serves only those who ask here. Told
that `1 + COS(x)` is nonnegative, sympy splits every root it builds of a product with that
factor, and `SQRT((1 + COS(x))*(1 - COS(x)))` ends as `2*ABS(SIN(x/2))*ABS(COS(x/2))`
where it is `ABS(SIN(x))`.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from math import comb
from typing import TypeVar

import sympy as sp
from sympy.core.cache import cacheit

from rederive.engine.enclosure import proved_sign
from rederive.engine.ranges import range_of
from rederive.engine.reach import expanded_terms

__all__ = [
    "negative",
    "nonnegative",
    "nonpositive",
    "nonzero",
    "positive",
    "sign",
    "signs",
    "sum_signs",
]

Signs = frozenset[int]

Found = TypeVar("Found")

#: Every sign: nothing is proved.
_ANY: Signs = frozenset({-1, 0, 1})

_POSITIVE: Signs = frozenset({1})
_NEGATIVE: Signs = frozenset({-1})
_ZERO: Signs = frozenset({0})
_NONNEGATIVE: Signs = frozenset({0, 1})
_NONPOSITIVE: Signs = frozenset({-1, 0})
_NONZERO: Signs = frozenset({-1, 1})


def positive(expression: sp.Basic) -> bool:
    """Whether `expression` is proved real and above zero."""
    return signs(expression) == _POSITIVE


def negative(expression: sp.Basic) -> bool:
    """Whether `expression` is proved real and below zero."""
    return signs(expression) == _NEGATIVE


def nonnegative(expression: sp.Basic) -> bool:
    """Whether `expression` is proved real and not below zero."""
    return signs(expression) <= _NONNEGATIVE


def nonpositive(expression: sp.Basic) -> bool:
    """Whether `expression` is proved real and not above zero."""
    return signs(expression) <= _NONPOSITIVE


def nonzero(expression: sp.Basic) -> bool:
    """Whether `expression` is proved real and not zero."""
    return 0 not in signs(expression)


def sign(expression: sp.Basic) -> int | None:
    """The sign of `expression`, -1, 0 or 1, where it is proved, else None."""
    found = signs(expression)
    return next(iter(found)) if len(found) == 1 else None


def signs(expression: sp.Basic) -> Signs:
    """The signs, of -1, 0 and 1, that the real values of `expression` may take, by the
    proofs of the module's docstring; all three where `expression` is not proved real.
    """
    if not isinstance(expression, sp.Expr):
        return _ANY
    if expression.is_number:
        return _by(_number_signs, expression) or _ANY
    known = _assumed_signs(expression)
    if len(known) == 1:
        return known
    return known & (_by(_range_signs, expression) or _ANY)


# Sympy asks separately whether a sum is positive and whether it is
# negative. One proof answers both questions.
@cacheit
def sum_signs(total: sp.Add) -> Signs:
    """The signs the symbolic sum `total` may take, by the proofs that sympy's handlers
    of the sign of a sum use where sympy's own reasoning finds none."""
    found = _ANY
    for proof in (_polynomial_signs, _offset_signs, _radical_signs):
        found &= _by(proof, total) or _ANY
        if len(found) == 1:
            break
    return found


def _by(proof: Callable[[sp.Expr], Found | None], expression: sp.Expr) -> Found | None:
    """What `proof` finds of `expression`, None where it finds nothing or fails."""
    try:
        return proof(expression)
    except Exception:
        return None


def _number_signs(value: sp.Expr) -> Signs:
    """A number's sign, independent of sympy's numeric assumptions."""
    if value is sp.S.Zero:
        return _ZERO
    if value is sp.S.Infinity:
        return _POSITIVE
    if value is sp.S.NegativeInfinity:
        return _NEGATIVE
    found = proved_sign(value)
    if found is not None:
        return frozenset({found})

    # ERF increases strictly from -1 to 1 and vanishes at zero. For finite u
    # of known nonzero sign, a + b*ERF(u) lies strictly between a and
    # a + b*SIGN(u) for rational a and nonzero rational b.
    offset, rest = value.as_coeff_Add(rational=True)
    scale, term = rest.as_coeff_Mul(rational=True)
    if isinstance(term, sp.erf) and scale:
        side = proved_sign(term.args[0])
        if side is not None:
            limit = offset + scale * side
            if offset >= 0 and limit >= 0:
                return _POSITIVE
            if offset <= 0 and limit <= 0:
                return _NEGATIVE
    return _ANY


def _assumed_signs(expression: sp.Expr) -> Signs:
    """The signs `expression` may take, as sympy's assumptions find them."""
    if expression.is_extended_positive:
        return _POSITIVE
    if expression.is_extended_negative:
        return _NEGATIVE
    if expression.is_zero:
        return _ZERO
    if expression.is_extended_nonnegative:
        return _NONNEGATIVE
    if expression.is_extended_nonpositive:
        return _NONPOSITIVE
    return _NONZERO if expression.is_extended_nonzero else _ANY


# -- polynomials ---------------------------------------------------------------

#: The highest degree of a polynomial whose sign is proved.
_DEGREE = 12

#: The most monomials a polynomial of its degree in its variables may have, which
#: bounds the work of multiplying it out.
_MONOMIALS = 500


def _polynomial_signs(expression: sp.Add) -> Signs | None:
    """The signs of a polynomial with rational coefficients in real variables, by
    completing squares where it is of degree two (see `_quadratic_signs`), else by its
    square-free factors (see `_factored_signs`); None where it is no such polynomial, or
    is seen to take both signs (see `_takes_both_signs`)."""
    polynomial = _rational_polynomial(expression)
    if polynomial is None:
        return None
    if polynomial.is_zero:
        return _ZERO
    if _takes_both_signs(polynomial):
        return None
    if polynomial.total_degree() == 2:
        return _quadratic_signs(polynomial)
    return _factored_signs(polynomial)


def _rational_polynomial(expression: sp.Add) -> sp.Poly | None:
    """The sum `expression` as a polynomial with rational coefficients in its variables,
    all of them real, or None where it is not one or is too large to be multiplied
    out."""
    degree = _degree(expression)
    # A polynomial of degree one takes every real value.
    if degree is None or degree < 2 or degree > _DEGREE:
        return None
    symbols = expression.free_symbols
    if not all(symbol.is_extended_real for symbol in symbols):
        return None
    if comb(len(symbols) + degree, degree) > _MONOMIALS:
        return None
    polynomial = sp.Poly(expression, *sorted(symbols, key=sp.default_sort_key))
    if not (polynomial.domain.is_QQ or polynomial.domain.is_ZZ):
        return None
    return polynomial


def _degree(expression: sp.Expr) -> int | None:
    """A bound of the total degree of a polynomial with rational coefficients, read
    from how it is written, without multiplying it out; None where it is not one."""
    if expression.is_Symbol:
        return 1
    if expression.is_Rational:
        return 0
    if isinstance(expression, sp.Pow):
        exponent = expression.exp
        if not (exponent.is_Integer and exponent.p >= 0):
            return None
        base = _degree(expression.base)
        return None if base is None else base * int(exponent)
    if isinstance(expression, (sp.Add, sp.Mul)):
        total = 0
        for arg in expression.args:
            degree = _degree(arg)
            if degree is None:
                return None
            total = max(total, degree) if expression.is_Add else total + degree
        return total
    return None


def _takes_both_signs(polynomial: sp.Poly) -> bool:
    """Whether a polynomial shows by its degrees, or its first and last terms, that it
    is positive at some real values and negative at others.

    One of odd degree, in all its variables or in one of them, takes both signs along a
    line. The first of its terms in lexicographic order outweighs the others together
    where the variables are large enough, an earlier one far larger than a later one,
    and the last does where they are small in the same way, so the polynomial has the
    signs of both, and both signs where one has a variable to an odd power: `x^2 - 4`
    and `x*y + y^2` are neither positive nor negative throughout.
    """
    if polynomial.total_degree() % 2:
        return True
    if any(power % 2 for power in polynomial.degree_list()):
        return True
    terms = polynomial.terms()
    (first, leading), (last, trailing) = terms[0], terms[-1]
    return (leading > 0) != (trailing > 0) or any(power % 2 for power in first + last)


def _factored_signs(polynomial: sp.Poly) -> Signs | None:
    """The signs of a polynomial by its square-free factors, or None.

    The polynomial keeps its sign if each factor of odd multiplicity does. A factor of
    even multiplicity is a square, which is zero at its roots, so the sign is then not
    strict. A factor is known to have no root only where the polynomial is in one
    variable (see `_rootless_sign`); in several, every factor has to be a square.
    """
    leading, factors = polynomial.sqf_list()
    sign, strict = (1 if leading > 0 else -1), True
    for factor, multiplicity in factors:
        rootless = _rootless_sign(factor)
        if rootless is not None:
            sign *= rootless**multiplicity
        elif multiplicity % 2 == 0:
            strict = False
        else:
            return None
    if strict:
        return frozenset({sign})
    return _NONNEGATIVE if sign > 0 else _NONPOSITIVE


def _rootless_sign(factor: sp.Poly) -> int | None:
    """The sign of a polynomial that is never zero over the reals, or None if it may
    be zero. Only a factor of a polynomial in one variable is decided, by counting real
    roots; one of a polynomial in several has all of them for its generators."""
    if not factor.is_univariate or factor.count_roots() != 0:
        return None
    return 1 if factor.LC() > 0 else -1


# Not `Matrix.is_positive_definite`: it eliminates without dividing, still in 1.15.0rc3,
# so that the entries double in length with each variable, and a form in 22 variables
# takes about 20 seconds.
def _quadratic_signs(polynomial: sp.Poly) -> Signs | None:
    """The signs of a polynomial of degree two, or None where it takes both.

    Its variables are taken out one after another by completing the square: `d*u^2 +
    2*u*l + r`, for a nonzero number `d` and `l` and `r` free of `u`, is `d*(u + l/d)^2 +
    r - l^2/d`. What is left is a number, the value where every square is zero, which
    some values of the variables reach. So the polynomial has one sign, or is zero too
    where that number is, if every `d` and the number have the same sign. Where `d` is
    zero but `l` is not, the polynomial is linear in `u` and takes both signs.
    """
    size = len(polynomial.gens) + 1
    # The matrix of the form, whose last row and column hold the terms of lower degree.
    form = [[Fraction(0)] * size for _ in range(size)]
    for monomial, coefficient in polynomial.terms():
        places = [
            index for index, power in enumerate(monomial) for _ in range(power)
        ] + [size - 1] * (2 - sum(monomial))
        half = Fraction(int(coefficient.p), 2 * int(coefficient.q))
        first, second = places
        form[first][second] += half
        form[second][first] += half
    side = 0
    for place in range(size - 1):
        row = form[place]
        pivot = row[place]
        if pivot == 0:
            if any(row[place:]):
                return None
            continue
        if side * pivot < 0:
            return None
        side = 1 if pivot > 0 else -1
        for other in range(place + 1, size):
            ratio = row[other] / pivot
            if ratio:
                for column in range(other, size):
                    form[other][column] -= ratio * row[column]
    least = form[-1][-1]
    if side * least < 0:
        return None
    if least == 0:
        return _NONNEGATIVE if side > 0 else _NONPOSITIVE
    return frozenset({side})


# -- numbers beside terms of one sign ------------------------------------------


def _offset_signs(total: sp.Add) -> Signs | None:
    """The sign of a sum whose numbers add up to one sign and whose other terms, taken
    together, are known never to have the opposite one, or None. Sympy adds up the signs
    of the terms one by one, and so sees neither that `SQRT(5) - 2` is positive nor that
    `SQRT(q^2 + 1) - q` is."""
    numbers, others = sp.sift(total.args, lambda term: term.is_number, binary=True)
    if not numbers:
        return None
    offset, rest = signs(sp.Add(*numbers)), sp.Add(*others)
    if offset == _POSITIVE and rest.is_extended_nonnegative:
        return _POSITIVE
    if offset == _NEGATIVE and rest.is_extended_nonpositive:
        return _NEGATIVE
    return None


# -- ranges --------------------------------------------------------------------


def _range_signs(expression: sp.Expr) -> Signs | None:
    """The signs of the values an expression takes, by interval arithmetic, or None."""
    reach = range_of(expression, {})
    return None if reach is None else reach.signs


# -- square roots that outweigh the rest of a sum -------------------------------

#: The most square roots of a symbolic radicand in a sum whose sign is found by
#: comparing squares. Each comparison asks the sign of a sum with one root fewer.
_ROOTS = 3

#: The most terms of such a sum. The sums this is for are small: Cardano's radicands,
#: such as `SQRT(27*a^2 + 4) - 3*SQRT(3)*a`, have two or three terms, and the square
#: roots of a conjugate pair, such as `2*SQRT(u^2 + v^2 + 2^(2/3)) + u - v`, three or
#: four.
_TERMS = 6

#: The most terms that such a sum, a radicand in it, or another part of it may have
#: multiplied out: the squares compared are, and the work grows with the square of the
#: terms. `SQRT((x + y + z + w)^6 + 1) - (x + y + z + w)^3` has a radicand of 85 terms,
#: and takes a millisecond; the longest a comparison at the cap was found to take is a
#: second and a half, for a sum of three roots and a power of 70 terms in five variables.
_EXPANDED = 100


# SymPy limitation, still in 1.15.0rc3: a sum is signed only where its terms share a
# sign, so `sqrt(27*a**2 + 4) - 3*sqrt(3)*a` is not known positive for real `a`, nor a
# cube root of it, though the square root always outweighs the other term.
def _radical_signs(total: sp.Add) -> Signs | None:
    """The sign of a symbolic sum `c*SQRT(A) + B`, for a nonzero number `c` and real `A`
    and `B`, by comparing squares, or None.

    Where `c^2*A - B^2` is positive, `A` is too, and `ABS(c)*SQRT(A)` exceeds
    `ABS(B)`, so the sum has the sign of `c`: `SQRT(27*a^2 + 4) - 3*SQRT(3)*a` is
    positive, the difference of squares being 4. Where `B^2 - c^2*A` is positive and
    `A` can't be negative, `B` outweighs the root and the sum has its sign, which must
    be known. Each comparison asks the sign of a sum with one square root fewer; a sum
    with more roots, or more terms, than the cases this is for is left undecided.
    """
    if len(total.args) > _TERMS:
        return None
    # Only a root multiplying a whole term can be compared with the
    # rest. Avoid walking every subtree of sums without such a term.
    if not any(
        factor.is_Pow and factor.exp is sp.S.Half and not factor.base.is_number
        for term in total.args
        for factor in sp.Mul.make_args(term)
    ):
        return None
    roots = {
        power
        for power in total.atoms(sp.Pow)
        if power.exp is sp.S.Half and not power.base.is_number
    }
    if not roots or len(roots) > _ROOTS:
        return None
    parts = total.atoms(sp.Add, sp.Mul, sp.Pow)
    if any(expanded_terms(part) > _EXPANDED for part in parts):
        return None
    for term in total.args:
        found = [factor for factor in sp.Mul.make_args(term) if factor in roots]
        if not found:
            continue
        # Several are one root of the product where no radicand is negative.
        if len(found) > 1 and not all(r.base.is_extended_nonnegative for r in found):
            continue
        root = sp.Mul(*found)
        radicand = sp.Mul(*(factor.base for factor in found))
        coefficient = term / root
        side = sign(coefficient) if coefficient.is_number else None
        rest = total - term
        if not side or rest.has(*found):
            continue
        if not (radicand.is_extended_real and rest.is_extended_real):
            continue
        outweighed = _outweighed(side, coefficient, radicand, rest)
        if outweighed is not None:
            return frozenset({outweighed})
    return None


def _outweighed(
    side: int, coefficient: sp.Expr, radicand: sp.Expr, rest: sp.Expr
) -> int | None:
    """The sign of `coefficient*SQRT(radicand) + rest`, `side` being the sign of the
    coefficient, by comparing squares (see `_radical_signs`), or None."""
    gap = sp.expand(coefficient**2 * radicand - rest**2)
    if gap.is_extended_positive:
        return side
    if radicand.is_extended_nonnegative and gap.is_extended_negative:
        if rest.is_extended_positive:
            return 1
        if rest.is_extended_negative:
            return -1
    return None
