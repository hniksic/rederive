"""The operands visible to polynomial arithmetic.

Sums, products and rational powers expose their bases. Every other operation,
including a power with a symbolic exponent, contributes a single generator.
Its variables still matter to ordering and its value to proofs, but multiplying
out a polynomial cannot multiply out the argument of a call. This applies to
numbers too, and before the normal form has sealed any calls.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from math import gcd, lcm
from typing import NamedTuple

import sympy as sp
from sympy.core.cache import cacheit

from rederive.engine.reach import EXPANSION, expanded_terms, explodes
from rederive.engine.signs import real_where_defined

__all__ = [
    "Quadratic",
    "common_factors",
    "expanded_form",
    "has_symbols",
    "is_compound",
    "is_kernel",
    "is_polynomial_operation",
    "kernel_names",
    "monic_reduced",
    "multiplied_out",
    "operands",
    "over_common_denominator",
    "powers_of",
    "rational_content",
    "rational_gcd",
    "square_of",
    "squares_reduced",
    "with_kernel_symbols",
]


@cacheit
def has_symbols(expression: sp.Basic) -> bool:
    """Whether a scalar has any free symbols.

    The writer and the coordinate table both ask at each level of a
    nested expression. Remember the boolean for the command instead
    of gathering the entire set of symbols on every visit.
    """
    return bool(expression.free_symbols)


def rational_gcd(coefficients: Sequence[sp.Rational]) -> sp.Rational:
    """The largest positive rational the `coefficients` are whole multiples of."""
    return sp.Rational(
        gcd(*(int(c.p) for c in coefficients)), lcm(*(int(c.q) for c in coefficients))
    )


def rational_content(total: sp.Add) -> tuple[sp.Rational, sp.Expr]:
    """Split off the positive rational shared by the top-level coefficients.

    Add.primitive also rescales floating coefficients. Our content is
    exact and rebuilding the sum flattens any terms left with weight 1.
    """
    coefficients = [term.as_coeff_Mul()[0] for term in total.args]
    if not all(coefficient.is_Rational for coefficient in coefficients):
        return sp.S.One, total
    content = rational_gcd(coefficients)
    if content == 1:
        return content, total
    return content, sp.Add(*(term / content for term in total.args))


def common_factors(
    total: sp.Add, eligible: Callable[[sp.Expr], bool]
) -> tuple[tuple[sp.Expr, ...], sp.Expr]:
    """Intersect the factors of every term and subtract their multiplicities.

    Fractional powers of the same base add on the principal branch. A
    symbolic power counts as one indivisible factor. Removing actual factors
    avoids relying on SymPy to recognize a quotient as one.
    """
    rows = []
    for term in total.args:
        powers = {}
        kept = []
        for factor in sp.Mul.make_args(term):
            base, power = factor.as_base_exp()
            if not power.is_Number:
                base, power = factor, sp.S.One
            if power.is_Rational and power > 0 and base.free_symbols and eligible(base):
                powers[base] = powers.get(base, sp.S.Zero) + power
            else:
                kept.append(factor)
        if not powers:
            return (), total
        rows.append((powers, kept))
    common = {
        b: min(p[b] for p, _ in rows)
        for b in rows[0][0] if all(b in p for p, _ in rows)
    }
    if not common:
        return (), total
    factors = tuple(b**n for b, n in common.items())
    rest = sp.Add(*(
        sp.Mul(*kept, *(b**(n - common.get(b, 0)) for b, n in powers.items()))
        for powers, kept in rows
    ))
    return factors, rest


def is_compound(term: sp.Basic) -> bool:
    """Whether a term has a sum as a factor, or a power of one to a positive integer or to
    a symbolic exponent."""
    for factor in sp.Mul.make_args(term):
        base, exponent = factor.as_base_exp()
        if base.is_Add and (
            exponent > 0 if exponent.is_Integer else not exponent.is_number
        ):
            # A linear combination of formal coordinates can stand for
            # one coefficient. Its choice of basis must not license
            # factoring a variable out of an otherwise flat sum.
            if not all(t.as_coeff_Mul()[1].is_Dummy for t in base.args):
                return True
    return False


def is_polynomial_operation(node: sp.Basic) -> bool:
    """Whether a polynomial calculation descends into this node."""
    return node.is_Add or node.is_Mul or (
        node.is_Pow and node.exp.is_Integer and node.exp > 0
    )


def is_kernel(node: sp.Basic, *, rational: bool = False) -> bool:
    """Whether a polynomial operation should treat this operand as indivisible."""
    if isinstance(node, sp.Pow):
        return not (node.exp.is_Integer if rational else node.exp.is_Rational)
    return not isinstance(node, (sp.Add, sp.Mul))


def operands(parts: Sequence[sp.Expr], *, rational: bool = False) -> Iterator[sp.Expr]:
    """The visible sums, products, powers and operands of a calculation.
    In a rational calculation even roots are indivisible."""
    pending = list(parts)
    while pending:
        node = pending.pop()
        if not is_kernel(node, rational=rational):
            pending.extend((node.base,) if node.is_Pow else node.args)
        yield node


def kernel_names(
    parts: Sequence[sp.Expr], *, rational: bool = False
) -> dict[sp.Expr, sp.Symbol]:
    """Name the compound generators. Over the rationals name constants too."""
    kernels = {
        e
        for e in operands(parts, rational=rational)
        if (not e.is_Atom or rational and not (e.is_Rational or e.is_Symbol))
        and is_kernel(e, rational=rational)
    }
    return {e: sp.Dummy() for e in sp.ordered(kernels)}


def with_kernel_symbols(
    parts: Sequence[sp.Expr],
) -> tuple[list[sp.Expr], dict[sp.Symbol, sp.Expr]]:
    """Give each compound generator a name for the duration of one operation."""
    names = kernel_names(parts)
    if not names:
        return list(parts), {}
    return [part.xreplace(names) for part in parts], {s: e for e, s in names.items()}


def multiplied_out(expression: sp.Expr) -> sp.Expr:
    """Distribute products and integer powers without rewriting any call."""
    (written,), back = with_kernel_symbols([expression])
    result = expanded_form(written, back)
    return result.xreplace(back) if back else result


def expanded_form(written: sp.Expr, back: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    """Multiply out in the same coordinates throughout an operation.
    In particular, keep the names when computing several norms of a sum."""
    result = sp.expand(written, power_exp=False, power_base=False, log=False)
    if not back:
        return result
    rules = [
        (symbol, square)
        for symbol, kernel in back.items()
        if (square := square_of(kernel)) is not None
    ]
    if rules:
        reduced = squares_reduced(result, rules)
        if reduced is not None:
            result = reduced
    return result


def square_of(
    kernel: sp.Expr, write: Callable[[sp.Expr], sp.Expr] = lambda e: e
) -> sp.Expr | None:
    """A kernel's square in the coordinates of the surrounding polynomial.

    Putting ABS(x+1) back after expansion would turn its square into a
    fresh (x+1)². Supply that relation before collecting, only for real
    arguments. Any calls introduced by the relation are strictly inner.
    """
    if isinstance(kernel, sp.Abs) and real_where_defined(kernel.args[0]):
        return write(kernel.args[0]) ** 2
    return None


def over_common_denominator(expression: sp.Expr) -> sp.Expr:
    """Combine fractions in the arithmetic, keeping symbolic powers upstairs.

    Otherwise together takes exp(-x) for a fraction with denominator exp(x).
    """
    (written,), back = with_kernel_symbols([expression])
    return sp.together(written).xreplace(back)


class Quadratic(NamedTuple):
    """Coefficients of a + b*t where t² = d.

    The generator itself is absent. Only its square enters multiplication,
    and no assumption on d (or on the choice of root) licenses division.
    """

    constant: sp.Expr
    linear: sp.Expr

    def at(self, t: sp.Expr) -> sp.Expr:
        return self.constant + self.linear * t

    def times(self, other: Quadratic, square: sp.Expr) -> Quadratic:
        a, b = self
        c, e = other
        return Quadratic(a * c + square * b * e, a * e + b * c)

    def conjugate(self) -> Quadratic:
        return Quadratic(self.constant, -self.linear)

    def norm(self, square: sp.Expr) -> sp.Expr:
        return self.constant**2 - square * self.linear**2

    def raised(self, n: int, square: sp.Expr, limit: int) -> Quadratic | None:
        """A nonnegative integer power by the binomial theorem."""
        if n >= limit or any(explodes(part, sp.Integer(n)) for part in self):
            return None
        powers = (
            (i, sp.binomial(n, i) * self.constant ** (n - i) * self.linear**i)
            for i in range(n + 1)
        )
        return self.reduced(powers, square, limit)

    @classmethod
    def reduced(
        cls, terms: Iterable[tuple[int, sp.Expr]], square: sp.Expr, limit: int
    ) -> Quadratic | None:
        """Sum c*t^n by t^(2k+j) = d^k*t^j. Count before multiplying out,
        including the terms introduced by d, which may itself be a sum."""
        parts = _residues(terms, 2, square, limit)
        if parts is None:
            return None
        return cls(parts.get(0, sp.S.Zero), parts.get(1, sp.S.Zero))


def _residues(
    terms: Iterable[tuple[int, sp.Expr]], degree: int, value: sp.Expr, limit: int
) -> dict[int, sp.Expr] | None:
    """Remainder in R[t]/(t^degree - value), by residue class of the exponent."""
    parts = {}
    for n, coefficient in terms:
        if coefficient == 0:
            continue
        k, j = divmod(n, degree)
        if k:
            if abs(n) > EXPANSION or explodes(value, sp.Integer(k)):
                return None
            coefficient *= value**k
        limit -= expanded_terms(coefficient)
        if limit < 0:
            return None
        parts.setdefault(j, []).append(coefficient)
    return {j: sp.Add(*column) for j, column in parts.items()}


def powers_of(
    expanded: sp.Expr, powers: dict[sp.Expr, int]
) -> Iterator[tuple[int, sp.Expr]]:
    """Read monomials over one generator. Each power is a single factor,
    e.g. x^(3/2) for the third power of SQRT(x). Remove it structurally,
    so a vanishing generator never occurs in a new denominator."""
    for term in sp.Add.make_args(expanded):
        factors = sp.Mul.make_args(term)
        for i, factor in enumerate(factors):
            if factor in powers:
                yield powers[factor], sp.Mul(*factors[:i], *factors[i + 1 :])
                break
        else:
            yield 0, term


def squares_reduced(
    expanded: sp.Expr, rules: Sequence[tuple[sp.Symbol, sp.Expr]], limit: int = EXPANSION
) -> sp.Expr | None:
    return monic_reduced(expanded, [(s, 2, d) for s, d in rules], limit)


def monic_reduced(
    expanded: sp.Expr, rules: Sequence[tuple[sp.Symbol, int, sp.Expr]], limit: int = EXPANSION
) -> sp.Expr | None:
    """Reduce an expanded polynomial by t^n = d, outer generators first.

    Each monomial t^(nk+j) has remainder d^k*t^j. This requires neither
    division by d nor a choice of branch for t.
    """
    result = expanded
    if len(sp.Add.make_args(result)) > limit:
        return None
    for symbol, degree, value in rules:
        powers = {
            power: int(power.exp)
            for power in result.atoms(sp.Pow)
            if power.base == symbol and power.exp.is_Integer and power.exp >= 1
        }
        if max(powers.values(), default=0) < degree:
            continue
        powers[symbol] = 1
        parts = _residues(powers_of(result, powers), degree, value, limit)
        if parts is None:
            return None
        result = multiplied_out(sp.Add(*(c * symbol**n for n, c in parts.items())))
        if len(sp.Add.make_args(result)) > limit:
            return None
    return result
