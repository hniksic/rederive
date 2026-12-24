"""Arithmetic and worksheet forms of exponentials.

For finite exponents and positive finite bases, exponentials are units.
Products add rational coordinates indexed by a base and an exponent term.
For example, `#e^(2*x - y)` has coordinates 2 along x and -1 along y.
The same coordinates clear denominators and supply a bounded polynomial
view for cancellation. The direction determines how the resulting powers
are combined. Factored arithmetic groups the surviving columns.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from math import gcd, lcm

import sympy as sp

from rederive.engine import positivity
from rederive.engine.enclosure import proved_sign
from rederive.engine.generators import (
    common_factors, multiplied_out, operands, rational_content, rational_gcd,
)
from rederive.engine.reach import expanded_terms, explodes

__all__ = [
    "BASE_BITS",
    "exponential_rows",
    "exponential_generators",
    "exponential_powers",
    "exponentials_multiplied_in",
    "exponentials_taken_out",
    "exponentials_written",
    "is_call",
    "is_exponential",
    "is_sum_of_exponentials",
    "one_base",
    "primitive_power",
    "sums_multiplied",
]

#: The most terms a power of a sum in an exponent is multiplied out to. About as many
#: exponentials as can still be read in a product: `#e^((x + 1)^20)` is one.
_POWER_TERMS = 12

#: The most terms a product in an exponent is multiplied out to.
_PRODUCT_TERMS = 1000

#: Limit the bases built by combining powers to those we can decompose again.
BASE_BITS = 256

#: The powers of the exponentials in a product, by the base and a term of the exponent.
type Axis = tuple[sp.Expr, sp.Expr]
type Powers = dict[Axis, sp.Rational]


def _finite(value: sp.Expr) -> bool:
    """Finite on its input domain, which excludes poles of a quotient."""
    if value.is_finite is True:
        return True
    if value.is_Add or value.is_Mul:
        return all(map(_finite, value.args))
    return bool(value.is_Pow and value.exp.is_Integer and _finite(value.base))


def is_exponential(factor: sp.Expr, *, finite: bool = True) -> bool:
    """A positive finite base raised to a variable exponent.

    Combining Laurent coordinates requires finiteness of the exponent.
    Ordering and extracting an identical factor only need the spelling.
    """
    if not isinstance(factor, (sp.Pow, sp.exp)):
        return False
    base, exponent = factor.as_base_exp()
    if not exponent.free_symbols or finite and not _finite(exponent):
        return False
    if base is sp.E:
        return True
    if base.is_finite is not True:
        return False
    return proved_sign(base) == 1 if base.is_number else positivity.positive(base)


def exponent_terms(exponent: sp.Expr) -> tuple[sp.Expr, ...]:
    """The terms of an exponent, by which exponentials are told apart: those of a sum,
    however many, with their products multiplied out, `x*(y + 1)` into `x*y` and `x`. A
    power of a sum with more than `_POWER_TERMS` terms is one thing, and so is a call, a
    root or a denominator, whatever it holds.

    A term has itself for its only term, and the sum of some terms has these, so that what
    is built of them is read back as what it was built of."""
    if not exponent.has(sp.Add):
        return sp.Add.make_args(exponent)
    whole: dict[sp.Expr, sp.Dummy] = {}

    def opened(node: sp.Expr) -> sp.Expr:
        if node.is_Atom:
            return node
        if node.is_Mul or node.is_Add:
            return node.func(*map(opened, node.args))
        if node.is_Pow and node.exp.is_Integer and node.exp > 0:
            power = opened(node.base) ** node.exp
            if expanded_terms(power) <= _POWER_TERMS:
                return power
        return whole.setdefault(node, sp.Dummy())

    terms: list[sp.Expr] = []
    for term in sp.Add.make_args(opened(exponent)):
        if expanded_terms(term) <= _PRODUCT_TERMS:
            term = multiplied_out(term)
        terms.extend(sp.Add.make_args(term))
    back = {symbol: node for node, symbol in whole.items()}
    # Added up, as terms of two products may meet.
    return sp.Add.make_args(sp.Add(*terms).xreplace(back))


def exponentials_written(
    product: sp.Expr, apart: bool, write: Callable[[sp.Expr], sp.Expr]
) -> sp.Expr:
    """`product` with its exponentials of one base written as one, `#e^(x + y)`, or with
    `apart` one for each term of an exponent, `#e^x*#e^y`. `write` writes an exponent that
    is new."""
    exponents: dict[sp.Expr, list[sp.Expr]] = {}
    others = []
    for factor in sp.Mul.make_args(product):
        if is_exponential(factor):
            base, exponent = primitive_power(factor)
            exponents.setdefault(base, []).append(exponent)
        else:
            others.append(factor)
    written = []
    for base, parts in exponents.items():
        if not apart and len(parts) == 1:
            written.append(sp.Pow(base, parts[0]))
            continue
        terms = [term for part in parts for term in exponent_terms(part)]
        if apart and not any(explodes(base, term) for term in terms):
            written += [sp.Pow(base, term) for term in terms]
        else:
            written.append(sp.Pow(base, write(sp.Add(*terms))))
    return sp.Mul(*others, *written) if written else product


def primitive_power(power: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """The base and exponent for both arithmetic and display.

    Write each positive rational as b^m with m as large as possible.
    This leaves 6^x whole and makes 36^x and 6^(2*x)
    identical without factoring 6. As in Sympy, 1/n contributes a minus
    sign to the exponent. Other fractions stay fractions. Only inspect
    bounded bases for perfect powers.
    """
    base, exponent = power.as_base_exp()
    if (
        base.is_Rational and base.is_positive
        and max(base.p.bit_length(), base.q.bit_length()) <= BASE_BITS
    ):
        perfect = sp.perfect_power(base)
        if perfect:
            return sp.Rational(perfect[0]), perfect[1] * exponent
    return base, exponent


def exponential_powers(product: sp.Expr) -> Powers:
    """The powers of the exponentials among the factors of `product`."""
    powers: Powers = {}
    for factor in sp.Mul.make_args(product):
        if is_exponential(factor):
            base, exponent = primitive_power(factor)
            for term in exponent_terms(exponent):
                number, rest = term.as_coeff_Mul()
                powers[base, rest] = powers.get((base, rest), sp.S.Zero) + number
    return {key: power for key, power in powers.items() if power}


# A quotient of degree n can leave n terms. Bound the new powers before
# handing them to the polynomial gcd, even when the input has only two terms.
_DEGREE = 24
_AXES = 8
_BITS = 256


def _axis(part: sp.Expr) -> tuple[Axis, sp.Rational]:
    """Keep x+y, -x-y and 2*x+2*y on one axis, also for a factored argument."""
    base, argument = primitive_power(part)
    power, unit = rational_content(argument) if argument.is_Add else argument.as_coeff_Mul()
    if unit.could_extract_minus_sign():
        power, unit = -power, -unit
    return (base, unit), power


def _pole(factor: sp.Expr) -> bool:
    return factor.is_Pow and factor.exp.is_Integer and factor.exp < 0 and factor.base.is_Add


def exponential_rows(total: sp.Add, quotient: Callable) -> sp.Expr:
    """Combine the rational functions of each exponential in a sum.

    A term with a pole and the polynomial that goes with it can be
    separated by other terms of the sum. Keep a common external factor
    as a coefficient. In particular x and x*exp(x) are different rows
    even though the same variable occurs in the exponential.
    """
    if not total.has(sp.Pow) or not any(
        _pole(f) for term in total.args for f in sp.Mul.make_args(term)
    ):
        return total
    groups = {}
    for term in total.args:
        axes = set()
        coefficient, factors = [], []
        for factor in sp.Mul.make_args(term):
            directions = {
                _axis(f)[0] for f in operands((factor,), rational=True)
                if is_exponential(f) and not f.has(sp.I)
            }
            axes.update(directions)
            (factors if directions or factor.is_Rational else coefficient).append(factor)
        if len(axes) == 1:
            (axis,) = axes
            groups.setdefault((axis, tuple(coefficient)), []).append((term, factors))

    combined = []
    used = set()
    for (axis, coefficient), group in groups.items():
        if len(group) < 2 or not any(_pole(f) for _, row in group for f in row):
            continue
        row = sp.Add(*(sp.Mul(*factors) for _, factors in group))
        fraction = _exponential_fraction(row, axis)
        if fraction is not None:
            top, bottom = fraction
            used.update(term for term, _ in group)
            combined.append(quotient([*coefficient, top], [bottom]))
    if not combined:
        return total
    return sp.Add(*combined, *(term for term in total.args if term not in used))


def _exponential_fraction(total: sp.Expr, axis: Axis) -> tuple[sp.Expr, sp.Expr] | None:
    """Collect a sum with a pole on one exponential axis over QQ(t).

    Take t = b^(g*u), with g the rational gcd of the powers along
    (b, u). Integer powers, including negative powers, now live in
    one field. In the reduced fraction N(t)/D(t), move the lowest
    power of D into every monomial of N. The denominator then has
    nonzero constant term and no common polynomial factor remains.
    For example, (t²+1)/(t³-t) becomes (t+t⁻¹)/(t²-1).

    A coarser step after cancellation merely divides all surviving
    indices by the same integer. The monomials still denote the same
    powers and the reduced Laurent fraction is unchanged. Only a
    finite nonzero exponential can supply this invertible generator.
    """
    # Bound the degrees *before* opening the field. For both addition
    # and multiplication the sum of the degrees bounds the degree of
    # either side of the resulting fraction. Integer powers multiply
    # that bound, as well as the bit cost of a rational coefficient.
    indices = {}
    weights = {}
    width = 0
    pending = [(total, 1)]
    while pending:
        part, weight = pending.pop()
        if part.is_Rational:
            width += weight * (part.p.bit_length() + part.q.bit_length() + 1)
            if width > _BITS * _DEGREE:
                return None
        elif part.is_Add or part.is_Mul:
            pending.extend((a, weight) for a in part.args)
        elif part.is_Pow and part.exp.is_Integer:
            weight *= abs(int(part.exp))
            if weight > _DEGREE:
                return None
            pending.append((part.base, weight))
        elif is_exponential(part):
            key, power = _axis(part)
            if key != axis or max(power.p.bit_length(), power.q.bit_length()) > _BITS:
                return None
            indices[part] = power
            weights[part] = weights.get(part, 0) + weight
            if len(indices) > _DEGREE:
                return None
        else:
            return None
    if not indices:
        return None
    step = rational_gcd(tuple(indices.values()))
    degrees = {part: int(power / step) for part, power in indices.items()}
    if sum(weights[part] * abs(n) for part, n in degrees.items()) > _DEGREE:
        return None

    t = sp.Dummy("t")
    field, _ = sp.field([t], sp.QQ)
    formal = total.xreplace({part: t**n for part, n in degrees.items()})
    try:
        fraction = field.from_expr(formal)
    except (ValueError, ZeroDivisionError):
        return None
    base, unit = axis
    shift = min(n for n, in fraction.denom)

    def polynomial(poly):
        return sp.Add(*(
            sp.QQ.to_sympy(c) * base**((n - shift) * step * unit)
            for (n,), c in poly.items()
        ))

    top, bottom = polynomial(fraction.numer), polynomial(fraction.denom)
    # A sum such as t + 1/(t²+1) is already more compact than its
    # expanded quotient. Keep it when all exponential rows are distinct.
    rows = [key for term in total.args if (key := _factors(term))]
    if len(set(rows)) == len(rows) and sp.count_ops(top / bottom) > sp.count_ops(total):
        return None
    return top, bottom


def exponential_generators(
    tops: list[sp.Expr], bottoms: list[sp.Expr], back: dict[sp.Symbol, sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr], dict[sp.Expr, sp.Expr]]:
    """Relate the exponential names in an existing polynomial view for a gcd.

    For each (base, term) the rational coefficients have a common measure g.
    With t = base^(g*term), the powers of t are integers. They may be negative,
    so move any monomial denominators across the fraction bar before the gcd.
    This is safe because every such t is finite and nonzero. No substitution
    reaches inside another generator, including a root or a function argument.
    """
    original = tops, bottoms, back
    names = [name for name, value in back.items() if is_exponential(value)]
    if len(names) < 2 or len(names) > _PRODUCT_TERMS:
        return original
    powers = {name: exponential_powers(back[name]) for name in names}
    coefficients: dict[Axis, list[sp.Rational]] = {}
    for row in powers.values():
        for axis, power in row.items():
            if not power.is_Rational or max(
                power.p.bit_length(), power.q.bit_length()
            ) > _BITS:
                return original
            coefficients.setdefault(axis, []).append(power)
    if len(coefficients) > _AXES or not any(len(c) > 1 for c in coefficients.values()):
        return original
    measures = {
        axis: sp.Rational(gcd(*(c.p for c in row)), lcm(*(c.q for c in row)))
        for axis, row in coefficients.items()
    }
    if any(explodes(base, term * g) for (base, term), g in measures.items()):
        return original
    generators = {axis: sp.Dummy("t") for axis in measures}
    replacements = {}
    for name, row in powers.items():
        degrees = {axis: int(c / measures[axis]) for axis, c in row.items()}
        if sum(map(abs, degrees.values())) > _DEGREE:
            return original
        replacements[name] = sp.Mul(*(generators[a] ** n for a, n in degrees.items()))
    sides = ([], [])
    for side, factors in enumerate((tops, bottoms)):
        for factor in factors:
            written = factor.xreplace(replacements)
            if written != factor and expanded_terms(written) > _PRODUCT_TERMS:
                return original
            if written != factor and any(
                p.exp.is_negative and p.base in generators.values()
                for p in written.atoms(sp.Pow)
            ):
                written, denominator = sp.fraction(sp.together(written))
                if not denominator.free_symbols <= set(generators.values()):
                    return original
                sides[1 - side].extend(sp.Mul.make_args(denominator))
            sides[side].append(written)
    restore = {
        name: base ** (measures[base, term] * term)
        for (base, term), name in generators.items()
    }
    # A surviving monomial already has a spelling. E.g. exp((x+1)*(y+1))
    # may have supplied four coordinates without ever needing distribution.
    restore.update(
        (monomial, back[name]) for name, monomial in replacements.items() if monomial != 1
    )
    return *sides, back | restore


def one_base(expressions: Iterable[sp.Expr]) -> bool:
    """Whether the exponentials in `expressions` have one base."""
    bases = {
        primitive_power(power)[0]
        for expression in expressions
        for power in expression.atoms(sp.Pow, sp.exp)
        if is_exponential(power)
    }
    return len(bases) == 1


def is_sum_of_exponentials(total: sp.Expr) -> bool:
    """Whether `total` is a sum of numbers times exponentials of one base."""
    return total.is_Add and one_base(total.args) and all(
        factor.is_number or is_exponential(factor)
        for term in total.args
        for factor in sp.Mul.make_args(term)
    )


def sums_multiplied(first: sp.Expr, second: sp.Expr) -> sp.Expr | None:
    """The product of two sums of exponentials of one base, one of them reciprocal,
    multiplied out, if some of its terms then add up or cancel, or None: `#e^(2*x) -
    #e^(-2*x)` for `#e^x - #e^(-x)` and `#e^x + #e^(-x)`."""
    if not (is_sum_of_exponentials(first) and is_sum_of_exponentials(second)):
        return None
    terms = [*first.args, *second.args]
    if not one_base(terms) or not any(
        power.is_negative for term in terms for power in exponential_powers(term).values()
    ):
        return None
    product = sp.Add(
        *(
            exponentials_written(term, False, lambda exponent: exponent)
            for term in sp.Add.make_args(multiplied_out(first * second))
        )
    )
    count = len(first.args) * len(second.args)
    return product if len(sp.Add.make_args(product)) < count else None


def _factors(term: sp.Expr) -> tuple[sp.Expr, ...]:
    """The actual factors, for removing a product without dividing by it.

    SymPy 1.14 and 1.15.0rc3 leave 2^(n+1)/2^(n+1) as two factors. Division
    would leave a common exponential again, indefinitely.
    """
    return tuple(f for f in sp.Mul.make_args(term) if is_exponential(f, finite=False))


def exponentials_taken_out(factors: list[sp.Expr]) -> list[sp.Expr]:
    """Separate the exponential factors common to *all* terms of a sum."""
    apart = []
    for factor in factors:
        base, power = factor.as_base_exp()
        if base.is_Add and power.is_Integer:
            shared, rest = common_factors(base, lambda f: is_exponential(f, finite=False))
            if shared:
                apart.extend(f**power for f in shared)
                factor = rest**power
        apart.append(factor)
    return apart


def is_call(factor: sp.Basic) -> bool:
    """A function of a variable or a power of one."""
    base = factor if isinstance(factor, sp.exp) else factor.as_base_exp()[0]
    return isinstance(base, sp.Function) and bool(factor.free_symbols)


def exponentials_multiplied_in(factors: list[sp.Expr]) -> list[sp.Expr] | None:
    """`factors` with a reciprocal exponential multiplied into a sum with an exponential
    that it cancels, as Derive writes `COSH` and `SINH`, or None where there is none:
    `(#e^(2*x) - 1)*#e^(-x)` is `#e^x - #e^(-x)`. What of its power is more than cancels
    stays a factor."""
    for place, factor in enumerate(factors):
        below = {key: -p for key, p in exponential_powers(factor).items() if p < 0}
        for index, top in enumerate(factors):
            shared = _cancelled_powers(top, below) if below and top.is_Add else {}
            if not any(term.free_symbols for _, term in shared):
                continue
            if not one_base([factor, top]):
                continue
            left = sp.Mul(
                *(key[0] ** ((p - below[key]) * key[1]) for key, p in shared.items())
            )
            rest = [other for i, other in enumerate(factors) if i not in (place, index)]
            spread = sp.Add(*(sp.Mul(term, factor, 1 / left) for term in top.args))
            return [*rest, left, spread]
    return None


def _cancelled_powers(total: sp.Add, below: Powers) -> Powers:
    """How much of the powers `below` the exponentials in the terms of `total` cancel."""
    return {
        key: min(power, below[key])
        for key, power in _highest_powers(total).items()
        if key in below and power > 0
    }


def _highest_powers(expression: sp.Expr) -> Powers:
    """The highest powers of the exponentials in `expression`, multiplied out."""
    if expression.is_Add:
        highest: Powers = {}
        for term in expression.args:
            for key, power in _highest_powers(term).items():
                highest[key] = max(highest.get(key, power), power)
        return highest
    powers = exponential_powers(expression)
    for factor in sp.Mul.make_args(expression):
        base, times = factor.as_base_exp()
        if base.is_Add and times.is_Integer and times > 0:
            for key, power in _highest_powers(base).items():
                powers[key] = powers.get(key, sp.S.Zero) + times * power
    return powers
