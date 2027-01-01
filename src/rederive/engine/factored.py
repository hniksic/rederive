"""The commutative arithmetic shared by reading, collection and writing.

A term is a rational times a finite map from factors to nonzero signed
integer multiplicities. A factor can itself be a sum. Sums are finite
maps from monomials to nonzero rationals with at least two rows. The
empty sum, a single row and a product consisting of a sum alone have
no separate representation. Neither the order of factors nor the side
of a fraction bar on which we encountered one enters its identity.

This algebra has a deliberately small signature. A nonintegral power
is a generator, with its branch already chosen. Even two powers with
the same base are distinct generators until the power algebra proves
that they can be joined. We never distribute a product of sums here.
A polynomial calculation can do that in its own coordinates.

SymPy implements algorithms on expressions exported by 'expression'.
The reverse map takes apart arithmetic, looking up named generators
before forming their parents. For layout, export an inert tree. In
particular, constructing a Mul must not undo the choice of a factor.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cmp_to_key
from math import gcd, lcm

import sympy as sp

from rederive.engine.exponentials import is_exponential
from rederive.engine.reach import POWER_DIGITS, digits, explodes

type Base = sp.Expr | Sum
type Monomial = frozenset[tuple[Base, int]]
type Value = Term | Sum


@dataclass(frozen=True, slots=True)
class Term:
    coefficient: sp.Rational
    powers: Monomial = frozenset()


@dataclass(frozen=True, slots=True)
class Sum:
    terms: frozenset[Term]


ZERO = Term(sp.S.Zero)


def generator(base: sp.Expr) -> Term:
    if base.is_Rational:
        return Term(base)
    if isinstance(base, sp.cot):
        # One generator for a unit and its inverse. Give both the
        # same row key before any sum or Laurent origin is chosen.
        return Term(sp.S.One, frozenset(((sp.tan(*base.args, evaluate=False), -1),)))
    if isinstance(base, sp.exp) and base.args[0].is_Integer:
        n = int(base.args[0])
        return Term(sp.S.One, _unit(n))
    scale = sp.S.One
    if isinstance(base, sp.Pow) and base.base.is_Integer and base.base > 1:
        # An integral shift belongs to the coefficient until the
        # product has its final scale. Thus extracting 1/2 from a
        # bracket cannot leave an unabsorbed 2 beside 2^(n+1).
        offset, rest = base.exp.as_coeff_Add()
        if offset and offset.is_Integer and rest.free_symbols and _small(base.base, offset):
            scale = base.base ** offset
            base = sp.Pow(base.base, rest, evaluate=False)
    return Term(scale, frozenset(((base, 1),)))


def _small(base: sp.Integer, offset: sp.Integer) -> bool:
    return abs(offset) * digits(base) <= POWER_DIGITS


def _scaled(value: Sum, scale: sp.Rational) -> Sum:
    return Sum(frozenset(Term(t.coefficient * scale, t.powers) for t in value.terms))


def _term(coefficient: sp.Rational, powers: Monomial) -> Value:
    if not coefficient:
        return ZERO
    if len(powers) == 1:
        base, n = next(iter(powers))
        if isinstance(base, Sum) and n == 1:
            # Scalar multiplication acts on the rows. A lone sum can
            # never be a row key, even after coefficients cancel.
            if coefficient == 1:
                return base
            return _scaled(base, coefficient)
    return Term(coefficient, powers)


def total(parts: Iterable[tuple[Value, int]]) -> Value:
    """Gather *all* contributions before dropping a zero or selecting a row."""
    rows: dict[Monomial, sp.Rational] = {}
    for value, sign in parts:
        for term in value.terms if isinstance(value, Sum) else (value,):
            key = term.powers
            rows[key] = rows.get(key, sp.S.Zero) + sign * term.coefficient
    terms = frozenset(Term(c, p) for p, c in rows.items() if c)
    if len(terms) > 1:
        return Sum(terms)
    if not terms:
        return ZERO
    term = next(iter(terms))
    return _term(term.coefficient, term.powers)


def primitive(value: Sum, power: int) -> tuple[sp.Rational, Sum]:
    """Extract the rational content before indexing the factor.

    Each bracket in a monomial is already primitive. Its content can
    therefore be read from the row coefficients alone. Dividing every
    row by the same nonzero number preserves all monomial keys. Leave
    powers beyond numeric reach intact.
    """
    numbers = [t.coefficient for t in value.terms]
    content = sp.Rational(gcd(*(c.p for c in numbers)), lcm(*(c.q for c in numbers)))
    # In a rectangular coefficient the sign is determined by the
    # real component, or the imaginary one when the real part vanishes.
    real = [t.coefficient for t in value.terms if (sp.I, 1) not in t.powers]
    if all(c < 0 for c in real or numbers):
        content = -content
    if content == 1 or abs(power) * digits(content) > POWER_DIGITS:
        return sp.S.One, value
    return content, _scaled(value, 1 / content)


def product(parts: Iterable[tuple[Value, int]]) -> Value:
    """Multiplication and division in one group of signed multiplicities.

    Denominators must already be admissible. In particular division by
    a literal zero belongs to extended arithmetic.
    """
    coefficient = sp.S.One
    powers: dict[Base, int] = {}
    for value, n in parts:
        if isinstance(value, Sum):
            scale, base = primitive(value, n)
            coefficient *= scale ** n
            powers[base] = powers.get(base, 0) + n
        else:
            if value.coefficient != 1:
                if n < 0 and not value.coefficient:
                    raise ZeroDivisionError
                if abs(n) > 1 and explodes(value.coefficient, sp.Integer(n)):
                    held = sp.Pow(expression(value, inert=True), n, evaluate=False)
                    powers[held] = powers.get(held, 0) + 1
                    continue
                coefficient *= value.coefficient ** n
            for base, degree in value.powers:
                powers[base] = powers.get(base, 0) + degree * n
    return _term(coefficient, frozenset((b, n) for b, n in powers.items() if n))


def grouped(value: Value) -> Value:
    """Collect rows with the same column, then extract common brackets.

    This is the last operation on a sum. A coefficient can itself be
    an entire sum, so it must participate in factor intersection. A
    renderer grouping terms here used to hide this factor until the
    next command.
    """
    if isinstance(value, Term):
        return value
    groups: dict[Monomial, list[Term]] = {}
    for term in value.terms:
        key = frozenset((b, n) for b, n in term.powers if is_exponential(b, finite=False))
        groups.setdefault(key, []).append(term)
    if any(key and len(group) > 1 for key, group in groups.items()):
        terms = []
        for key, group in groups.items():
            if not key or len(group) == 1:
                terms.extend(group)
                continue
            coefficient = total((_term(t.coefficient, t.powers - key), 1) for t in group)
            if isinstance(coefficient, Sum):
                coefficient = _common(coefficient, column=True)
            terms.append(product(((Term(sp.S.One, key), 1), (coefficient, 1))))
        value = total((t, 1) for t in terms)
        if isinstance(value, Term):
            return value
    return _common(value, column=False)


def _common(value: Sum, *, column: bool) -> Value:
    """Extract the common monomial of a coefficient by signed valuations.

    A shared pole contributes the minimum exponent, so a/x + 1/x²
    beside one exponential gives (a*x + 1)/x². Outside a column
    preserve the polynomial rows unless a bracket is common to all.
    """
    rows = [dict(t.powers) for t in value.terms]
    common = set(rows[0]).intersection(*rows[1:])
    if not common:
        return value
    powers = frozenset((b, min(p[b] for p in rows)) for b in common)
    if not column and not any(
        n > 0 and (isinstance(b, Sum) or isinstance(b, sp.Pow) and b.base.is_Add)
        for b, n in powers
    ):
        return value
    factor = Term(sp.S.One, powers)
    rest = total((product(((t, 1), (factor, -1))), 1) for t in value.terms)
    return product(((factor, 1), (rest, 1)))


def read(
    expr: sp.Expr,
    names: Mapping[sp.Expr, sp.Expr] | None = None,
    *,
    make: Callable[[Value], Value] | None = None,
) -> Value:
    """Fold a computational view. 'make' owns each newly formed parent.

    Names outside arithmetic, e.g. under a radical, belong to the
    operation on that generator. Leave the generator opaque on import
    unless a name in its arguments actually needs resolving.
    """
    done = {}

    def visit(node: sp.Expr) -> Value:
        if node in done:
            return done[node]
        if node.is_Add:
            value = total((visit(a), 1) for a in node.args)
        elif node.is_Mul:
            value = product((visit(a), 1) for a in node.args)
        elif (
            node.is_Pow and node.exp.is_Integer and not node.base.is_Rational
            and not explodes(node.base, node.exp)
        ):
            value = product(((visit(node.base), int(node.exp)),))
        elif names and node in names:
            return generator(names[node])
        elif names and not node.is_Atom and not names.keys().isdisjoint(node.free_symbols):
            restored = node.xreplace(names)
            if restored.is_Add or restored.is_Mul:
                return visit(restored)
            value = generator(restored)
        else:
            value = generator(node)
        done[node] = make(value) if make else value
        return done[node]

    return visit(expr)


_order = cmp_to_key(sp.Basic.compare)


def _times(coefficient: sp.Rational, factors: list[sp.Expr]) -> sp.Expr:
    factors.sort(key=_order)
    if coefficient != 1:
        factors.insert(0, coefficient)
    return sp.Mul._from_args(tuple(factors))


def _plus(terms: list[sp.Expr]) -> sp.Expr:
    return sp.Add._from_args(tuple(sorted(terms, key=_order)))


def expression(value: Value, *, inert: bool = False) -> sp.Expr:
    """An ordinary computational expression, or an inert copy of the value."""
    return _export(value, inert)


def layout(value: Value, *, apart: bool = False) -> sp.Expr:
    """Export the worksheet representative without evaluating its arithmetic."""
    return _export(presentation(value), True, pack=not apart)


def _display_rows(term: Term) -> tuple[sp.Rational, Monomial]:
    """Move an artificial common denominator back into one bracket.

    Only a single bracket to the first power gives an unambiguous
    placement. Keep a symbolic quotient on one line. Prefer fractions
    only if every denominator shrinks and the total size decreases.
    Primitive content on readback recovers the original scale.
    """
    scale, powers = term.coefficient, term.powers
    if scale.q == 1 or any(n < 0 for _, n in powers):
        return scale, powers
    brackets = [b for b, n in powers if isinstance(b, Sum) and n == 1]
    if len(brackets) != 1:
        return scale, powers
    bracket = brackets[0]
    fraction = sp.Rational(1, scale.q)
    if digits(fraction) > POWER_DIGITS:
        return scale, powers
    rows = _scaled(bracket, fraction)

    def width(value: Sum) -> int:
        # Count numerator digits (including implicit units), slashes
        # and denominator digits. Signs and monomials are unchanged.
        return sum(len(str(abs(t.coefficient))) for t in value.terms)

    if (
        all(t.coefficient.q < scale.q for t in rows.terms)
        and width(rows) < width(bracket) + 1 + len(str(scale.q))
        # A bracket retained beyond numerical reach can itself have
        # nonunit content. Only use a spelling with the exact inverse.
        and primitive(rows, 1) == (fraction, bracket)
    ):
        return sp.Integer(scale.p), powers - {(bracket, 1)} | {(rows, 1)}
    return scale, powers


def _export(value: Value, inert: bool, *, pack: bool | None = None) -> sp.Expr:
    """Only layout selects a worksheet spelling for row denominators and powers."""
    def emit(v: Value) -> sp.Expr:
        if isinstance(v, Sum):
            rows = [emit(t) for t in v.terms]
            return _plus(rows) if inert else sp.Add(*rows)
        if not v.powers:
            return v.coefficient
        scale, powers = (v.coefficient, v.powers) if pack is None else _display_rows(v)
        factors = []
        for b, n in powers:
            if b is sp.E:
                factors.append(sp.exp(n))
                continue
            base = emit(b) if isinstance(b, Sum) else b
            # Restore the same head in both exports. An enclosing
            # call must see identical operands whether it was typed
            # or introduced by a change of basis.
            if n < 0 and isinstance(base, sp.tan):
                base, n = sp.cot(*base.args, evaluate=False), -n
            factors.append(base if n == 1 else sp.Pow(base, n, evaluate=not inert))
        if pack and abs(scale) != 1:
            # Combine the final scale with integral powers. The inverse
            # in generator removes the offset before indexing the row.
            factors.sort(key=_order)
            for i, f in enumerate(factors):
                if not (isinstance(f, sp.Pow) and f.base.is_Integer and f.base > 1
                        and f.exp.free_symbols and not f.exp.as_coeff_Add()[0]):
                    continue
                count = sp.multiplicity(f.base, abs(scale))
                if count and _small(f.base, count):
                    scale /= f.base ** count
                    factors[i] = f.base ** (f.exp + count)
        return _times(scale, factors) if inert else sp.Mul(scale, *factors)

    return emit(value)


def presentation(value: Value) -> Value:
    """Choose worksheet coordinates, still within the arithmetic algebra.

    A polynomial in e can shift its origin by a unit. Choose the shift
    separately in each part of a rectangular sum.
    """
    def monomial(t: Term, *, shift: bool) -> Value:
        replacements = {}
        for b, n in t.powers:
            if not isinstance(b, Sum):
                continue
            factor = _hyperbolic(b) if n == 1 else None
            if factor is not None and not _circular_factor(t):
                factor = None
            if factor is None and shift:
                factor = _laurent(b)
            if factor is None:
                factor = components(b)
            if factor != b:
                replacements[b, n] = factor, n
        if not replacements:
            return t
        rest = Term(t.coefficient, t.powers.difference(replacements))
        return product(((rest, 1), *replacements.values()))

    def components(bracket: Sum) -> Value:
        # A circular wave can occur in any row, even under a common factor.
        rows = [(t, monomial(t, shift=False)) for t in bracket.terms]
        if all(t is row for t, row in rows):
            return bracket
        return total((row, 1) for _, row in rows)

    if isinstance(value, Term):
        return monomial(value, shift=True)
    parts = []
    for rows in sp.sift(value.terms, lambda t: (sp.I, 1) in t.powers, binary=True):
        if not rows:
            continue
        if len(rows) == 1:
            parts.append(monomial(rows[0], shift=True))
        else:
            component = Sum(frozenset(rows))
            parts.append(_laurent(component) or components(component))
    return total((v, 1) for v in parts)


def _circular_factor(term: Term) -> bool:
    """A sine or cosine, possibly in a sum such as COS(x) + SIN(x)."""
    return any(
        isinstance(b, (sp.sin, sp.cos))
        or isinstance(b, Sum) and any(_circular_factor(t) for t in b.terms)
        for b, _ in term.powers
    )


def _hyperbolic(value: Sum) -> Value | None:
    """Keep the two components of a complex wave readable after exponential arithmetic."""
    if len(value.terms) != 2:
        return None
    terms = {}
    for row in value.terms:
        if len(row.powers) != 1:
            return None
        (base, n), = row.powers
        if base is sp.E:
            angle = sp.Integer(n)
        elif isinstance(base, sp.exp):
            angle = n * base.args[0]
        else:
            return None
        terms[angle] = row.coefficient
    if len(terms) != 2:
        return None
    a, b = terms
    if a != -b or not a.is_real:
        return None
    if a.could_extract_minus_sign():
        a, b = b, a
    if terms[a] == terms[b]:
        return read(2 * terms[a] * sp.cosh(a))
    if terms[a] == -terms[b]:
        return read(2 * terms[a] * sp.sinh(a))
    return None


def _laurent(value: Sum) -> Value | None:
    """Translate a Laurent polynomial in e to minimum exponent zero.

    The nonzero constant in the translated polynomial makes the
    extracted power recoverable. All shifts are on integer indices.
    """
    rows = {}
    for t in value.terms:
        if not t.powers:
            n = 0
        elif len(t.powers) == 1:
            base, n = next(iter(t.powers))
            if base is not sp.E:
                return None
        else:
            return None
        rows[n] = t.coefficient
    lowest = min(rows)
    if lowest >= 0:
        return None
    sign = -1 if rows[max(rows)] < 0 else 1
    polynomial = total((Term(c, _unit(n - lowest)), sign) for n, c in rows.items())
    return product(((Term(sp.Integer(sign), _unit(lowest)), 1), (polynomial, 1)))


def _unit(n: int) -> Monomial:
    return frozenset(((sp.E, n),)) if n else frozenset()
