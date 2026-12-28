"""The antiderivative of a rational function, in the real form Derive writes.

Sympy's `ratint` splits a rational function into rational and logarithmic parts
(Horowitz-Ostrogradsky), writes the logarithmic part as sums of `a*LN(h(a, x))` over
the roots `a` of a polynomial `q` (Lazard-Rioboo-Trager), and turns each conjugate pair
into a real logarithm and arctangent, as Derive prints it. In sympy 1.14 that last step
loses roots: where the roots' coordinates involve a cube root, as for `1/(x^6 + 16)`,
counting real roots raises a `DomainError` that is taken to mean "no roots". Two pairs
are silently dropped, and `INT(1/(x^6 + 16), x)` returns a third of the answer. For a
quintic such as `1/(x^5 + 16)` it can't find the roots at all and leaves a `ROOT_SUM`
despite an answer in radicals.

So rational integrands bypass sympy's `integrate`. They are split with `ratint`'s
public helpers `ratint_ratpart` and `ratint_logpart`, and the logarithmic part is made
real here from the roots of `q`: each conjugate pair gives a logarithm and an
arctangent via `log_to_atan`, and each known-real root a logarithm. If not all roots
are found, or a root's realness is undecidable, the sum stays a `RootSum`. For
simple poles we write it over the roots of the original denominator where possible
(see `_root_sum`). Only documented sympy API is used.

Upstream commit 9bef76b40d39842c063599e98b919c0b3e09fee7 ("fix(integrals): don't lose
roots in ratint", PR 28189, merged 2025-07-09, after 1.14.0 and unreleased at the time
of writing) makes `log_to_real` do what `_real_form` does. Once sympy includes it, this
module and `_of_a_rational_function` in `integration.indefinite` can go, and rational
integrands can use sympy's `doit`. Two differences need keeping or upstreaming first:
`_real_form` gives up on a root with no conjugate that isn't known real, whereas
upstream assumes it real and puts `#i` into the answer for `1/(x^4 + x + 1)`; and
`ratint` doesn't avoid the roots of parametric quadratics, as `_over_each_factor`
does.
"""

from __future__ import annotations

import sympy as sp
from sympy.core.evalf import PrecisionExhausted
from sympy.core.sorting import ordered
from sympy.integrals.rationaltools import log_to_atan, ratint_logpart, ratint_ratpart
from sympy.polys.polyroots import roots

from rederive.engine import positivity
from rederive.engine.reach import expands_within_reach

__all__ = [
    "derivative_over_poles",
    "formal_root",
    "over_a_parametric_quadratic",
    "rational_antiderivative",
]


# SymPy issue, fixed in 1.15.0rc3, so drop this with 1.15: ratint loses the conjugate
# pairs of roots whose coordinates involve a cube root, as described in the module
# docstring; 1.15.0rc3 includes PR 28189, the fix for
# https://github.com/sympy/sympy/issues/28186, which reports another symptom of the same
# loss. The two differences that docstring lists still need keeping or upstreaming.
def rational_antiderivative(
    integrand: sp.Basic,
    variable: sp.Basic,
    binomials: bool = False,
    formal: bool = False,
) -> sp.Basic | None:
    """An antiderivative of a rational function of the variable, or None.

    Follows `ratint`'s steps via its public helpers; only the real form of the
    logarithmic part is done here. None if the integrand isn't a rational function of
    the variable or sympy's polynomial arithmetic fails on it.

    With `binomials`, a parametric quadratic without a linear term, `b^2*x^2 + c^2`,
    is handled like one with a linear term rather than over its roots.

    With `formal`, the square root of `4*a*c - b^2` in such a quadratic's arctangent
    takes each squared factor's base out unchanged, sign and all (`a*b` for
    `a^2*b^2`). The formula differentiates back for any square root, and this one
    prints without `ABS`.
    """
    if integrand.is_rational_function(variable) is not True:
        return None
    try:
        return _antiderivative(integrand, variable, binomials, formal)
    except Exception:
        return None


def over_a_parametric_quadratic(
    integrand: sp.Basic, variable: sp.Basic, binomials: bool = False
) -> bool:
    """Whether the integrand is a rational function of the variable whose denominator
    has a `_parametric_quadratic` factor (with `binomials`, including ones without a
    linear term).

    Its antiderivative is written here as in integral tables, with a logarithm and an
    arctangent of the quadratic, and nothing elsewhere gives a shorter one.
    """
    if integrand.is_rational_function(variable) is not True:
        return False
    try:
        _, factors = sp.factor_list(sp.denom(sp.cancel(integrand)), variable)
        return any(
            _parametric_quadratic(sp.Poly(factor, variable), binomials)
            for factor, _ in factors
        )
    except Exception:
        return False


def _antiderivative(
    integrand: sp.Basic,
    variable: sp.Basic,
    binomials: bool = False,
    formal: bool = False,
) -> sp.Basic:
    p, q = integrand.as_numer_denom()
    surds = _surds(integrand, variable)
    if surds:
        domain = {"extension": surds}
        p, q = sp.Poly(p, variable, **domain), sp.Poly(q, variable, **domain)
    else:
        domain = {}
        p = sp.Poly(p, variable, composite=False, field=True)
        q = sp.Poly(q, variable, composite=False, field=True)
    coefficient, p, q = p.cancel(q)
    polynomial, p = p.div(q)
    result = polynomial.integrate(variable).as_expr()
    if p.is_zero:
        return coefficient * result
    rational, remainder = ratint_ratpart(p, q, variable)
    numerator, denominator = remainder.as_numer_denom()
    numerator = sp.Poly(numerator, variable, **domain)
    denominator = sp.Poly(denominator, variable, **domain)
    polynomial, numerator = numerator.div(denominator)
    result += rational + polynomial.integrate(variable).as_expr()
    if not numerator.is_zero:
        split = _over_each_factor(
            numerator, denominator, variable, binomials, repeated=rational != 0
        )
        if split is None and surds:
            result += sum(
                (
                    _logarithmic(n, factor, variable)
                    for n, factor in _over_surd_factors(
                        numerator, denominator, variable, surds
                    )
                ),
                sp.S.Zero,
            )
        elif split is None:
            result += _logarithmic(numerator, denominator, variable)
        else:
            pieces, by_roots = split
            result += _merged(
                sum(
                    _of_a_factor(n, factor, variable, formal, by_roots)
                    for n, factor in pieces
                ),
                variable,
            )
    return coefficient * result


def _logarithmic(numerator: sp.Poly, denominator: sp.Poly, x: sp.Basic) -> sp.Basic:
    """The integral of a proper fraction over a squarefree denominator, via
    `ratint_logpart`, made real by `_real_form` where possible."""
    t = sp.Dummy("t")
    result = sp.S.Zero
    for h, q in ratint_logpart(numerator, denominator, x, t):
        _, h = h.primitive()
        real = _real_form(h, q, x, t)
        if real is None:
            factors = _factors(q)
            terms = []
            for factor in factors:
                term = _real_form(h, factor, x, t) if len(factors) > 1 else None
                if term is None:
                    term = _root_sum(h, factor, numerator, denominator, t)
                terms.append(term)
            real = sp.Add(*terms)
        result += real
    return result


def _root_sum(
    h: sp.Poly, q: sp.Poly, numerator: sp.Poly, denominator: sp.Poly, t: sp.Dummy
) -> sp.Basic:
    """Write a remaining sum of logarithms over the poles of N/D.

    At each simple root r of D the coefficient of LN(x - r) is N(r)/D'(r).
    For monic linear h this just reindexes the sum, preserving even the
    branches of the logarithms. A higher degree h groups several poles with
    a common residue in one logarithm, which we leave together.
    """
    if (
        h.degree() == 1
        and h.LC() == 1
        and numerator.domain in (sp.ZZ, sp.QQ)
        and denominator.domain in (sp.ZZ, sp.QQ)
    ):
        d = denominator.to_field()
        derivative = d.diff()
        if q.degree() == d.degree():
            return _over_poles(d, numerator, derivative, t)
        # Some residues already gave explicit logarithms or arctangents.
        # Select just the roots r of D for which q(N(r)/D'(r)) = 0.
        # D is squarefree, so D' is invertible modulo D.
        residue = (numerator * derivative.invert(d)).rem(d)
        test = d.zero
        for coefficient in q.all_coeffs():
            test = (test * residue + coefficient).rem(d)
        poles = d.gcd(test)
        if poles.degree() == q.degree():
            # For this factor P, the partial fraction A/P has residue
            # A(r)/P'(r), hence A = residue * P' modulo P. This removes
            # the contributions of unrelated factors before differentiation.
            bottom = poles.diff()
            top = (residue * bottom).rem(poles)
            # Sometimes the original ratio reduces further, e.g. for
            # 1/(x*(x^4+x+1)) it is simply -1/(3*t+4) on the quartic.
            n, m = numerator.rem(poles), derivative.rem(poles)
            if n.degree() + m.degree() < top.degree() + bottom.degree():
                top, bottom = n, m
            return _over_poles(poles, top, bottom, t)
    return sp.RootSum(q, sp.Lambda(t, t * sp.log(h.as_expr())), quadratic=True)


def _over_poles(poles: sp.Poly, top: sp.Poly, bottom: sp.Poly, t: sp.Dummy) -> sp.Basic:
    """The sum of top(t)/bottom(t) * LN(x-t), with rational content outside."""
    x = poles.gen
    a, top = top.primitive()
    b, bottom = bottom.primitive()
    if top.LC() < 0:
        a, top = -a, -top
    if bottom.LC() < 0:
        b, bottom = -b, -bottom
    weight = top.as_expr() / bottom.as_expr()
    body = weight.xreplace({x: t}) * sp.log(x - t)
    return (a / b) * sp.RootSum(poles.replace(t), sp.Lambda(t, body))


def derivative_over_poles(total: sp.RootSum, x: sp.Symbol) -> sp.Basic | None:
    """Differentiate the sum of w(t)*LN(x - t) over the roots of D(t).

    This reverses `_over_poles`. The derivative is a proper fraction N/D
    with residue w(r) at each simple root r. Thus N = w*D' modulo D,
    which gives the whole numerator without expanding a symmetric
    function of all the roots. Require rational coefficients and a
    weight defined at every root.
    """
    (t,), body = total.fun.args
    if t == x or total.poly.gen != t or total.poly.domain not in (sp.ZZ, sp.QQ):
        return None
    weight, logarithm = body.as_independent(x, as_Add=False)
    if logarithm != sp.log(x - t) or weight.free_symbols - {t}:
        return None
    if not expands_within_reach(weight):
        return None
    denominator = sp.Poly(total.poly.as_expr(), t, domain=sp.QQ)
    if not denominator.is_sqf:
        return None
    top, bottom = (sp.Poly(part, t, domain=sp.QQ) for part in sp.fraction(weight))
    residue = top * bottom.invert(denominator)
    numerator = (residue * denominator.diff()).rem(denominator)
    return numerator.as_expr(x) / denominator.as_expr(x)


def _factors(q: sp.Poly) -> list[sp.Poly]:
    """The irreducible factors of `q`, or just `q` if factoring fails."""
    try:
        _, factors = q.factor_list()
    except Exception:
        return [q]
    return [factor for factor, _ in factors] or [q]


# SymPy limitation, much reduced in 1.15.0rc3: `ratint_logpart` takes seconds to minutes
# over a denominator of several factors with parameters: for `1/((x - a)*(x - b)*(x -
# c))` 94 seconds in 1.14 and 3.4 in 1.15.0rc3, for `1/((b + c*x)*(a**2 - x**2))` 4.7 and
# 0.1.
def _over_each_factor(
    numerator: sp.Poly,
    denominator: sp.Poly,
    x: sp.Basic,
    binomials: bool = False,
    *,
    repeated: bool = False,
) -> tuple[list[tuple[sp.Poly, sp.Poly]], bool] | None:
    """The proper fraction split into partial fractions over the irreducible factors of
    its squarefree denominator, as (numerator, factor) pairs, with whether a quadratic
    proved to have real roots is to be integrated over them (see `_of_a_factor`); or
    None where the integral is left to `_logarithmic` as a whole.

    The fraction is split where a factor is a `_parametric_quadratic`. The roots of
    `a*x^2 + b*x + c` are radicals in its coefficients, and a logarithmic part over
    them is a page of nested square roots that takes later steps many seconds to
    process. Partial fractions over the irreducible factors, as in integral tables,
    need no quadratic roots. Every quadratic beside such a factor is written by the
    formula too: over the roots of `x^2 - 2`, `INT(1/((x^2 + a*x + b)*(x^2 - 2)), x)`
    takes five times as long, for a longer answer.

    It is also split where the factors have a parameter and none is beyond a
    quadratic, except for two simple linear factors. `ratint_logpart` finds
    the residues as the roots of one polynomial, by a resultant with the parameters in its
    coefficients, which takes seconds for `INT(1/((b + c*x)*(a^2 - x^2)), x)` and
    minutes for `INT(1/((x - a)*(x - b)*(x - c)), x)`, and leaves each logarithm an
    argument of pages to cancel. Over the factors each residue is one division, and
    each integral a logarithm, or a logarithm and an arctangent. A quadratic
    proved to have real roots is integrated over them here, as it is by itself.

    Two linear factors alone give just logarithms, which the manual rules
    may combine. With repeated poles there is also a rational part. Retaining
    `a*x + b` then avoids both the extra denominator of `LN(x + b/a)` and
    a search for a simpler primitive (see `integration.form._plainly_rational`).
    """
    _, factors = sp.factor_list(denominator.as_expr(), x)
    factors = [sp.Poly(factor, x, field=True) for factor, _ in factors]
    # A parameter that is no polynomial, as `SQRT(a)`, comes out as a factor of its
    # own, which is none of the fraction's.
    factors = [factor for factor in factors if factor.degree() > 0]
    quadratic = any(_parametric_quadratic(factor, binomials) for factor in factors)
    degrees = sorted(factor.degree() for factor in factors)
    several = (
        len(factors) > 1
        and degrees[-1] <= 2
        and (repeated or degrees != [1, 1])
        and any(not c.is_number for factor in factors for c in factor.all_coeffs())
    )
    if not quadratic and not several:
        return None
    numerator = sp.Poly(numerator.as_expr(), x, field=True)
    denominator = sp.Poly(denominator.as_expr(), x, field=True)
    product = sp.Poly(sp.Mul(*(f.as_expr() for f in factors)), x, field=True)
    # The denominator is the product of the factors times this constant.
    scale = sp.cancel(denominator.LC() / product.LC())
    pieces = []
    for factor in factors:
        cofactor = product.exquo(factor)
        piece = (numerator * cofactor.invert(factor)).rem(factor)
        piece = sp.Poly(sp.cancel(piece.as_expr() / scale), x, field=True)
        if not piece.is_zero:
            pieces.append((piece, factor))
    return pieces, not quadratic


# SymPy limitation, still in 1.15.0rc3: polynomials with a surd such as `sqrt(2)` in
# their coefficients default to the `EX` domain, where `cancel`, `ratint_ratpart` and the
# resultant in `ratint_logpart` never reduce the coefficients: for a quartic over `(t**2 +
# 1)**2*(t**4 + 8*t**3 + 2*t**2 - 8*t + 1)` with `sqrt(2)` in the numerator they swell to
# thousands of digits, `ratint_logpart` fails after seconds, and sympy's `integrate`
# doesn't finish in ten minutes. Over the field the surds generate they stay small.
def _surds(integrand: sp.Basic, variable: sp.Basic) -> list[sp.Basic] | None:
    """The square roots of rationals in the coefficients of a rational function, as the
    generators of the field to compute in, or None if there are none, or the
    coefficients have other irrational parts or more than `_SURDS` of them."""
    surds = set()
    for power in integrand.atoms(sp.Pow):
        if power.has(variable):
            if not power.exp.is_Integer:
                return None
            continue
        if not (power.base.is_Rational and power.base.is_positive):
            return None
        if not power.exp.is_Rational or power.exp.q != 2:
            return None
        surds.add(sp.sqrt(power.base))
    if not surds or len(surds) > _SURDS:
        return None
    if (
        integrand.free_symbols - {variable}
        or integrand.has(sp.I)
        or integrand.atoms(sp.NumberSymbol, sp.Function)
    ):
        return None
    return sorted(surds, key=sp.default_sort_key)


#: The most square roots `_surds` takes as generators of the field.
_SURDS = 2


def _over_surd_factors(
    numerator: sp.Poly, denominator: sp.Poly, x: sp.Basic, surds: list[sp.Basic]
) -> list[tuple[sp.Poly, sp.Poly]]:
    """The proper fraction split into partial fractions over the irreducible factors of
    its squarefree denominator over the field the surds generate, as (numerator,
    factor) pairs.

    Over `QQ(SQRT(2))` the quartic `t^4 + 8*t^3 + 2*t^2 - 8*t + 1` is a product of two
    quadratics. Integrated over the whole denominator, the resultant in `ratint_logpart`
    still has coefficients of hundreds of digits; over each factor apart it is small.
    """
    _, factors = denominator.factor_list()
    factors = [factor for factor, _ in factors]
    product = factors[0]
    for factor in factors[1:]:
        product *= factor
    scale = denominator.LC() / product.LC()
    pieces = []
    for factor in factors:
        cofactor = product.exquo(factor)
        piece = (numerator * cofactor.invert(factor)).rem(factor)
        piece = sp.Poly(sp.radsimp(piece.as_expr() / scale), x, extension=surds)
        if not piece.is_zero:
            pieces.append((piece, factor))
    return pieces


def _parametric_quadratic(factor: sp.Poly, binomials: bool = False) -> bool:
    """Whether the factor is a quadratic with a non-numeric coefficient and a linear
    term (or any such quadratic with `binomials`)."""
    if factor.degree() != 2:
        return False
    coefficients = factor.all_coeffs()
    linear = binomials or coefficients[1] != 0
    return linear and not all(c.is_number for c in coefficients)


def _merged(value: sp.Basic, x: sp.Basic) -> sp.Basic:
    """The sum with logarithms of polynomials sharing a coefficient merged:
    `k*LN(u) + k*LN(v)` becomes `k*LN(u*v)`.

    The two differ by a multiple of `2*pi*#i`, constant wherever `u` and `v` are
    nonzero, so both are antiderivatives. This rejoins factors that
    `_over_each_factor` split apart, as in `-LN(x^3 + a^3)/3`.
    """
    groups: dict[sp.Basic, list[sp.Basic]] = {}
    others = []
    for term in sp.Add.make_args(value):
        k, rest = term.as_independent(x, as_Add=False)
        if isinstance(rest, sp.log) and rest.args[0].is_polynomial(x):
            for known in groups:
                if sp.cancel(known - k) == 0:
                    groups[known].append(rest.args[0])
                    break
            else:
                groups[k] = [rest.args[0]]
        else:
            others.append(term)
    merged = [k * sp.log(sp.expand(sp.Mul(*args))) for k, args in groups.items()]
    return sp.Add(*others, *merged)


def _of_a_factor(
    numerator: sp.Poly,
    factor: sp.Poly,
    x: sp.Basic,
    formal: bool = False,
    by_roots: bool = False,
) -> sp.Basic:
    """The integral of a partial fraction over one irreducible factor.

    Over a quadratic `a*x^2 + b*x + c`, with `d = 4*a*c - b^2`, the integral of `(m*x
    + n)/(a*x^2 + b*x + c)` is `m/(2*a)*LN(a*x^2 + b*x + c) + (2*a*n - b*m)/a*ATAN((2*a*x
    + b)/SQRT(d))/SQRT(d)`. For negative `d` this is the `ATANH` form, via the
    arctangent of an imaginary argument, and still an antiderivative between the
    factor's real roots. Where `a` or `d` is zero it is undefined rather than wrong.

    With `by_roots`, a quadratic whose `d` is proved negative, so that its roots are
    real, is left to `_logarithmic`, which writes a logarithm for each root:
    `LN(x - SQRT(2))` for `x^2 - 2`, as the integral of `1/(x^2 - 2)` has it.
    """
    if factor.degree() == 1:
        return sp.factor(numerator.LC() / factor.LC()) * sp.log(factor.as_expr())
    if factor.degree() != 2:
        return _logarithmic(numerator, factor, x)
    a, b, c = factor.all_coeffs()
    m, n = numerator.all_coeffs() if numerator.degree() == 1 else (0, numerator.LC())
    d = sp.expand(4 * a * c - b**2)
    if by_roots and positivity.negative(d):
        return _logarithmic(numerator, factor, x)
    result = sp.factor(m / (2 * a)) * sp.log(factor.as_expr())
    if formal and b == 0:
        # d/dx ATAN(r_a*x/r_c)/(r_a*r_c) = 1/(r_c^2 + r_a^2*x^2), for any roots r_a, r_c
        # of a and c.
        root_a, root_c = formal_root(a), formal_root(c)
        return result + sp.factor(n / (root_a * root_c)) * sp.atan(root_a * x / root_c)
    root = formal_root(d) if formal else sp.sqrt(d)
    result += sp.factor((2 * a * n - b * m) / a) * sp.atan((2 * a * x + b) / root) / root
    return result


def formal_root(value: sp.Basic) -> sp.Basic:
    """A square root of the value, with each squared factor's base taken out as is,
    sign and all: `a` for `a^2`. Useful where only the square matters."""
    outside, inside = sp.S.One, sp.S.One
    for factor in sp.Mul.make_args(sp.factor(value)):
        base, exponent = factor.as_base_exp()
        if exponent.is_Integer and exponent % 2 == 0:
            outside *= base ** (exponent // 2)
        else:
            inside *= factor
    return outside * sp.sqrt(inside)


def _real_form(h: sp.Poly, q: sp.Poly, x: sp.Basic, t: sp.Basic) -> sp.Basic | None:
    """The sum of `a*LN(h(a, x))` over the roots `a` of `q`, in real form, or None.

    For a conjugate pair `u +- i*v`, with `h(u + i*v, x)` split into `A + i*B`, the
    pair's two terms sum to `u*LN(A^2 + B^2)` plus `v` times the arctangent
    `log_to_atan` makes of `A` and `B`; a real root `r` contributes `r*LN(h(r, x))`.
    """
    separated = _roots_real_complex(q)
    if separated is None:
        return None
    reals, complexes = separated
    u, v = sp.Dummy("u"), sp.Dummy("v")
    split = sp.collect(h.as_expr().xreplace({t: u + sp.I * v}).expand(), sp.I, evaluate=False)
    a, b = split.get(sp.S.One, sp.S.Zero), split.get(sp.I, sp.S.Zero)
    result = sp.S.Zero
    for r_u, r_v in complexes:
        A = sp.Poly(a.xreplace({u: r_u, v: r_v}), x)
        B = sp.Poly(b.xreplace({u: r_u, v: r_v}), x)
        result += r_u * sp.log((A**2 + B**2).as_expr()) + r_v * log_to_atan(A, B)
    for r in reals:
        result += r * sp.log(h.as_expr().subs(t, r))
    return result


def _roots_real_complex(q: sp.Poly) -> tuple[dict, dict] | None:
    """The real roots of `q` and one root of each conjugate pair, or None.

    None if `roots` finds fewer roots than the degree, or a root has no conjugate and
    isn't known real: the quartic formula writes the roots of `x^4 + x + 1` via the
    cube root of a complex number, their conjugates are other expressions, and summing
    them individually would put complex coefficients into a real answer.

    Conjugates are matched symbolically via `conjugate`, and for numeric real `q` also
    by value: `roots` writes each root of `16777216*t^8 + 1` differently, so none is
    the symbolic conjugate of another. For real `q` a value match is a true pair; it
    is written via the real and imaginary parts of the shorter root, which must be
    known real.

    Also None if a root contains a cube or higher root of an irrational number, as
    often happens with Cardano's formula. For `INT(1/(x^3 - x^2 + 1), x)`, later
    steps (`log_to_atan` first) test coefficients for zero using
    minimal polynomials that take minutes to build, for a pages-long answer. Keep
    the RootSum here. For a standalone INT, `integration.cubic_antiderivative`
    writes out the logarithms and arctangent directly from the real factors.
    Roots of rationals, as in `1/(x^6 + 16)`, and nested square roots are fine here.
    """
    found = roots(q)
    if sum(found.values()) != q.degree():
        return None
    if any(_past_square_roots(r) for r in found):
        return None
    numeric = all(c.is_number and c.is_extended_real for c in q.all_coeffs())
    reals: dict = {}
    complexes: dict = {}
    remaining = list(found)
    while remaining:
        r = remaining.pop()
        conjugate = r.conjugate()
        if r != conjugate and conjugate in remaining:
            remaining.remove(conjugate)
            r_re, r_im = r.as_real_imag()
        elif r.is_extended_real:
            reals[r] = found[r]
            continue
        elif not numeric or (conjugate := _conjugate_by_value(r, remaining)) is None:
            return None
        else:
            remaining.remove(conjugate)
            r = min(r, conjugate, key=sp.count_ops)
            r_re, r_im = r.as_real_imag()
            if not (r_re.is_extended_real and r_im.is_extended_real):
                return None
        _, r_im = ordered([r_im, -r_im])
        complexes[(r_re, r_im)] = found[r]
    return reals, complexes


def _conjugate_by_value(r: sp.Basic, others: list) -> sp.Basic | None:
    """The unique element of `others` numerically equal to the conjugate of `r`, or None
    (also if `r` is real, or a value can't be computed to full accuracy).

    `others` are the roots of the real polynomial not yet paired, which hold the
    conjugate of `r`, itself a root. Each value is computed to 30 digits, an accuracy
    `evalf` ensures by its error control or raises for (as in sympy's own sign tests),
    so the conjugate lies within the tolerance of 1e-20: a lone root within it is the
    conjugate, and where two are, none is taken.
    """
    try:
        value = sp.N(r, 30, strict=True)
        if abs(sp.im(value)) <= sp.Float("1e-20", 30) * (1 + abs(value)):
            return None
        tolerance = sp.Float("1e-20", 30) * abs(value)
        close = [
            other
            for other in others
            if abs(sp.N(other, 30, strict=True) - sp.conjugate(value)) <= tolerance
        ]
    except PrecisionExhausted:
        return None
    return close[0] if len(close) == 1 else None


def _past_square_roots(root: sp.Basic) -> bool:
    """Whether the root contains a cube or higher root of an irrational number (see
    `_roots_real_complex`)."""
    return any(
        power.exp.is_Rational and power.exp.q > 2 and not power.base.is_Rational
        for power in root.atoms(sp.Pow)
    )
