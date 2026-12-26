"""Real factors of an irreducible rational cubic and the fractions over them.

Use the same Cardano and Viète roots as Solve. The partial fractions follow
from the coefficients and roots directly, so verifying a trigonometric
identity by multiplying the factors back out is unnecessary.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from rederive.engine import positivity


def radicals(
    q: sp.Expr, discriminant: sp.Expr, *, rational_scale: bool = False
) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """The common scale and two signed real cube roots of Cardano's formula for
    t^3 + p*t + q, with D = q^2/4 + p^3/27 positive. The scale is the cube root
    of the rational content of the first radicand. For real factors keep
    only a rational scale so that the same radicals recur in the linear
    factor, the quadratic's coefficients and the arctangent."""
    if not discriminant.is_positive:
        return None
    surd = sp.sqrt(discriminant)
    content = (surd - q / 2).as_content_primitive()[0]
    if rational_scale and not surd.is_Rational:
        content = sp.cbrt(content).as_coeff_Mul()[0] ** 3
    roots = []
    for radicand in (surd - q / 2, -surd - q / 2):
        primitive = sp.expand(radicand / content)
        sign = positivity.sign(primitive)
        if sign is None:
            return None
        roots.append(sign * sp.cbrt(sign * primitive))
    return sp.cbrt(content), *roots


@dataclass(frozen=True)
class Cubic:
    """A monic cubic x^3 + b*x^2 + c*x + d with one or three distinct real roots."""

    polynomial: sp.Poly
    roots: tuple[sp.Expr, ...]
    width: sp.Expr | None = None

    def quadratic(self) -> sp.Expr:
        """The other two roots together, by division by x - r."""
        x = self.polynomial.gen
        _, b, c, _ = self.polynomial.all_coeffs()
        (r,) = self.roots
        return x**2 + (b + r) * x + c + (b + r) * r

    def product(self) -> sp.Expr:
        x = self.polynomial.gen
        linear = sp.Mul(*(x - r for r in self.roots))
        return linear if len(self.roots) == 3 else linear * self.quadratic()

    def fractions(self, numerator: sp.Poly) -> list[tuple[sp.Expr, sp.Expr]]:
        """N/P as (numerator, denominator) pairs for a proper fraction.

        At a simple root r the coefficient of 1/(x-r) is N(r)/P'(r).
        Substitute directly, keeping powers of a sum of radicals intact.
        For P = (x-r)*Q the remaining numerator L satisfies
        N = residue*Q + (x-r)*L. Its two leading coefficients determine L,
        and the constant term agrees since the difference vanishes at r.
        """
        p = self.polynomial
        x = p.gen
        residue = numerator.as_expr() / p.diff().as_expr()
        parts = [(residue.xreplace({x: r}), x - r) for r in self.roots]
        if len(parts) == 1:
            (r,) = self.roots
            weight = parts[0][0]
            slope = numerator.nth(2) - weight
            intercept = numerator.nth(1) - weight * p.nth(2) + (slope - weight) * r
            parts.append((slope * x + intercept, self.quadratic()))
        return parts


def real_factors(denominator: sp.Poly) -> Cubic | None:
    """The monic part of an irreducible rational cubic, except pure cubes
    after translation, for which the binomial rules already suffice."""
    if denominator.degree() != 3 or denominator.domain not in (sp.ZZ, sp.QQ):
        return None
    polynomial = denominator.monic()
    _, b, c, d = polynomial.all_coeffs()
    p = c - b**2 / 3
    if not p or not polynomial.is_irreducible:
        return None
    q = 2 * b**3 / 27 - b * c / 3 + d
    discriminant = q**2 / 4 + p**3 / 27
    if discriminant < 0:
        # Viète's three real roots, the same trig form as Solve.
        roots = tuple(sp.roots(polynomial, trig=True))
        return Cubic(polynomial, roots) if len(roots) == 3 else None
    found = radicals(q, discriminant, rational_scale=True)
    if found is None:
        return None
    scale, first, second = found
    # The conjugate roots differ by i times this width. It is the square
    # root of 4*C - B^2 for the remaining quadratic x^2 + B*x + C.
    width = sp.sqrt(3) * scale * (first - second)
    return Cubic(polynomial, (scale * (first + second) - b / 3,), width)


def fractions(
    numerator: sp.Poly, denominator: sp.Poly
) -> tuple[list[tuple[sp.Expr, sp.Expr]], sp.Expr | None] | None:
    """Partial fractions and the width of the conjugate pair, if any."""
    if numerator.domain not in (sp.ZZ, sp.QQ) or numerator.degree() >= 3:
        return None
    cubic = real_factors(denominator)
    if cubic is None:
        return None
    scaled = numerator.to_field().quo_ground(denominator.LC())
    return cubic.fractions(scaled), cubic.width
