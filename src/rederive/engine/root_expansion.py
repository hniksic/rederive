"""Write a sum over polynomial roots as explicit terms for Expand.

Complex substitutes each root. For a sum of simple fractions or logarithms,
raDical combines conjugate terms into a real fraction or its integral.
"""

from __future__ import annotations

import sympy as sp

from rederive.engine import cubics, positivity
from rederive.engine.boundary import Amount
from rederive.engine.reach import manageable


def expanded_sum(
    total: sp.RootSum, amount: Amount, *, fraction_in: sp.Symbol | None = None
) -> sp.Expr:
    """Expand one irreducible factor, or keep the sum if any root is missing.

    For full partial fractions in x the summand is w(t)/(x-t)^k. The weight
    w is already polynomial in t. For logarithms reduce it before substituting
    the roots.
    """
    polynomial = total.poly
    if polynomial.domain in (sp.ZZ, sp.QQ):
        roots = _roots(polynomial)
    elif amount is Amount.COMPLEX:
        roots = list(sp.roots(polynomial))
    else:
        return total
    if len(roots) != polynomial.degree():
        return total
    term = total.fun
    if fraction_in is None and polynomial.domain in (sp.ZZ, sp.QQ):
        reduced = _polynomial_weight(total)
        if reduced is not None:
            term = reduced
        elif amount is Amount.RADICAL and not all(root.is_real for root in roots):
            return total
    if amount is Amount.COMPLEX:
        return sp.Add(*(term(root) for root in roots))

    terms = []
    remaining = set(roots)
    for root in roots:
        if root not in remaining:
            continue
        remaining.remove(root)
        if root.is_real:
            terms.append(term(root))
            continue
        mate = root.conjugate()
        if mate not in remaining:
            return total
        remaining.remove(mate)
        a, b = root.as_real_imag()
        sign = positivity.sign(b)
        if not sign:
            return total
        pair = _conjugates(term, a, sign * b, fraction_in)
        if pair is None:
            return total
        terms.append(pair)
    return sp.Add(*terms)


def _polynomial_weight(total: sp.RootSum) -> sp.Lambda | None:
    """Write w(t)*LN(x-t) with a polynomial weight at the roots of p(t).

    Invert the denominator modulo p before inserting the roots. This keeps
    sums of complex radicals out of denominators, both for the displayed
    terms and for subsequent arithmetic on the coefficients.
    """
    (t,), body = total.fun.args
    weight, logarithm = body.as_independent(sp.log, as_Add=False)
    if not isinstance(logarithm, sp.log) or not manageable(weight):
        return None
    if weight.free_symbols - {t} or not weight.is_rational_function(t):
        return None
    p = sp.Poly(total.poly.as_expr(t), t, domain=sp.QQ)
    top, bottom = (sp.Poly(part, t) for part in sp.fraction(weight))
    if any(part.domain not in (sp.ZZ, sp.QQ) for part in (top, bottom)):
        return None
    residue = (top * bottom.invert(p)).rem(p)
    return sp.Lambda(t, residue.as_expr() * logarithm)


def _conjugates(
    term: sp.Lambda, a: sp.Expr, b: sp.Expr, x: sp.Symbol | None
) -> sp.Expr | None:
    """Combine the terms at a + i*b and a - i*b for b > 0.

    For a simple fraction w(t)/(x-t) with w(a +/- i*b) = u +/- i*v, the
    sum has numerator 2*u*(x-a) - 2*v*b and denominator (x-a)^2 + b^2.
    For w(t)*LN(x-t) it is u times the log of that denominator minus
    twice v times the argument of x-a-i*b, for real x.
    """
    (t,), body = term.args
    fraction = x is not None
    if fraction:
        weight, pole = body.as_independent(x, as_Add=False)
        if pole != 1 / (x - t):
            return None
    else:
        weight, logarithm = body.as_independent(sp.log, as_Add=False)
        if not isinstance(logarithm, sp.log):
            return None
        x = logarithm.args[0] + t
        if x.has(t) or x.is_real is not True:
            return None

    real, imag = sp.Dummy(real=True), sp.Dummy(real=True)
    # Pair powers of t before multiplying by their coefficients. The
    # numerator can have parameters, even complex ones: the coefficients
    # are the same at both roots, not conjugated at the second.
    u = v = sp.S.Zero
    for (power,), coefficient in sp.Poly(weight, t).terms():
        left, right = ((real + sp.I * imag) ** power).as_real_imag()
        u += coefficient * left
        v += coefficient * right
    values = {real: a, imag: b}
    u, v = u.xreplace(values), v.xreplace(values)
    square = (x - a)**2 + b**2
    if fraction:
        return 2 * u * x / square - 2 * (u * a + v * b) / square
    # The argument is ATAN((x-a)/b) - pi/2. Keep the constant even
    # for an antiderivative: Expand must preserve the given value.
    return u * sp.log(square) + v * (sp.pi - 2 * sp.atan((x - a) / b))


def _roots(p: sp.Poly) -> list[sp.Expr]:
    """Roots of a rational factor or the cubic resolvent of a quartic."""
    if p.degree() == 3:
        cubic = cubics.real_factors(p)
        if cubic is not None:
            if cubic.width is None:
                return list(cubic.roots)
            (r,) = cubic.roots
            center = -(cubic.polynomial.nth(2) + r) / 2
            offset = sp.I * cubic.width / 2
            return [r, center + offset, center - offset]
    if p.degree() == 4:
        return _quartic(p)
    return list(sp.roots(p, trig=True))


def _sqrt(value: sp.Expr) -> sp.Expr:
    """Expose the imaginary unit so opposite roots match as conjugates."""
    return sp.I * sp.sqrt(-value) if positivity.negative(value) else sp.sqrt(value)


def _quartic(p: sp.Poly) -> list[sp.Expr]:
    """Ferrari's formula with a positive real root of the resolvent.

    Translate to z^4 + a*z^2 + b*z + c. Factoring into two monic quadratics
    with linear coefficients s and -s gives constant terms
    (a + s^2 - b/s)/2 and (a + s^2 + b/s)/2. Their product must be c,
    giving a cubic in u = s^2. For b != 0 it has a positive root since its
    constant term is negative. Any such root gives both quadratics.
    """
    _, h, j, k, m = p.monic().all_coeffs()
    shift = -h / 4
    a = j - 6 * shift**2
    b = k + 2 * j * shift - 8 * shift**3
    c = m + k * shift + j * shift**2 - 3 * shift**4
    if not b:
        if a**2 >= 4 * c:
            # A biquadratic with real values for z^2.
            return [
                shift + sign * _sqrt((-a + side * sp.sqrt(a**2 - 4 * c)) / 2)
                for side in (-1, 1)
                for sign in (-1, 1)
            ]
        u = 2 * sp.sqrt(c) - a
    else:
        t = p.gen
        resolvent = sp.Poly(t**3 + 2 * a * t**2 + (a**2 - 4 * c) * t - b**2, t)
        candidates = _roots(resolvent)
        u = next((r for r in candidates if positivity.positive(r)), None)
        if u is None:
            return []
    s = sp.sqrt(u)
    roots = []
    for side in (-1, 1):
        center = shift - side * s / 2
        delta = -2 * a - u + side * 2 * b / s
        spread = _sqrt(delta) / 2
        roots.extend((center + spread, center - spread))
    return roots
