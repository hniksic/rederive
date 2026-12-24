"""Powers of finished operands and products over shared bases or exponents."""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd

import sympy as sp

from rederive.engine.branches import RealPower
from rederive.engine.context import Branch, Context, Direction
from rederive.engine.exponentials import (
    BASE_BITS,
    exponent_terms,
    primitive_power,
)
from rederive.engine.ordering import main_order
from rederive.engine.positivity import positive
from rederive.engine.reach import explodes
from rederive.engine.rewriting import bounded
from rederive.engine.roots import Roots

_QUARTER_TURNS = {sp.S.NegativeOne: 2, sp.I: 1, -sp.I: -1}


def on_branch(power: sp.Basic, branch: Branch) -> sp.Basic:
    """On Branch Any even nested nonintegral exponents can multiply."""
    if not isinstance(power, sp.Pow):
        return power
    base, exponent = power.args
    if branch is Branch.ANY and isinstance(base, (sp.Pow, sp.exp)):
        inner, times = base.as_base_exp()
        return inner ** (times * exponent)
    return power


def power(power: sp.Basic, context: Context) -> sp.Basic:
    """Construct one power from its base and exponent.

    Exponential Collect keeps an exponential intact. Otherwise each term
    u*LN(b) contributes b^u, and the terms without a log stay over e.
    Expand splits ordinary powers where Sympy can prove the identity.
    Auto keeps the base and the exponent whole except for a constant
    phase in the Gaussian units. That brings alternating signs into
    coefficients, as in (-1)^(n + 1) + (-1)^n.
    """
    base, exponent = primitive_power(power)
    if power.is_Pow and (base, exponent) != power.args:
        power = sp.Pow(base, exponent)
    collect = context.exponential is Direction.COLLECT
    if exponent.has(sp.log):
        if base is sp.E and not collect:
            powers, standing = [], []
            for term in exponent_terms(exponent):
                factor = _log_power(base, term, context.order)
                if factor is None:
                    standing.append(term)
                else:
                    powers.append(factor)
            if powers:
                return sp.Mul(*powers, sp.exp(sp.Add(*standing)))
        else:
            factor = _log_power(base, exponent, None)
            if factor is not None:
                return factor
    if collect or not (exponent.is_Add or base.is_Mul):
        return power
    if context.exponential is Direction.EXPAND:
        return bounded(power, _apart_power)
    if exponent.is_Add and base in _QUARTER_TURNS:
        offset, rest = exponent.as_coeff_Add()
        turns = offset * _QUARTER_TURNS[base]
        if turns and turns.is_Integer:
            return sp.I**(turns % 4) * base**rest
    return power


def _log_power(
    base: sp.Expr, term: sp.Expr, order: Sequence[str] | None
) -> sp.Expr | None:
    """Choose one logarithm as a base, leaving its cofactor as exponent.

    For positive rationals, a^LN(b), b^LN(a) and exp(LN(a)*LN(b)) share
    the smaller base in every mode. Otherwise choose the main variable
    when expanding exp, keeping complex constants in their principal form.
    """
    if base is not sp.E and not (base.is_Rational and base.is_positive):
        return None
    logs, numbers = [], []
    for factor in sp.Mul.make_args(term):
        inner, times = factor.as_base_exp()
        if not isinstance(inner, sp.log) or not (times.is_Integer and times > 0):
            continue
        if times == 1:
            logs.append(inner)
        argument = inner.args[0]
        if argument.is_Rational and argument.is_positive:
            numbers.extend([inner] * min(2, int(times)))
    if base is not sp.E:
        numbers = [log for log in numbers if log.args[0] < base]
    if len(numbers) >= (2 if base is sp.E else 1):
        chosen = min(numbers, key=lambda log: log.args[0])
    elif order is not None and logs and not (term.is_number and term.is_real is not True):
        chosen = min(logs, key=lambda log: _mainness(log.args[0], order))
    else:
        return None
    argument, exponent = chosen.args[0], (term / chosen) * sp.log(base)
    if explodes(argument, exponent):
        return None
    return argument**exponent


def _mainness(argument: sp.Basic, order: Sequence[str]) -> tuple[int, int]:
    """A sort key that puts the argument with the most main variable first, and numbers
    last."""
    names = {symbol.name for symbol in argument.free_symbols}
    if not names:
        return (1, 0)
    return (0, main_order({*names, *order}, order).index(main_order(names, order)[0]))


def _apart_power(power: sp.Expr) -> sp.Expr:
    """Only distribute the outer exponent and base. A finished operand may
    contain other products and sums for which distribution is inappropriate."""
    base, exponent = power.as_base_exp()
    if exponent.is_Add and not any(explodes(base, term) for term in exponent.args):
        power = sp.expand_power_exp(power, deep=False)
    if not base.is_Mul:
        return power
    return sp.Mul(*(
        sp.expand_power_base(factor, deep=False) for factor in sp.Mul.make_args(power)
    ))


def solver_head(node: sp.Basic, context: Context) -> sp.Basic:
    """Combine powers for search without the worksheet's display choices."""
    if node.is_Mul and node.is_commutative:
        return _joined_power_product(node, context.branch)
    return on_branch(node, context.branch)


def product(value: sp.Basic, context: Context) -> sp.Basic:
    """How the direct factors of this product share powers.

    Expand already has separate factors. Under Collect, positive bases
    beside an exponential can share its exponent, including a^x * exp(x).
    In both Auto and Collect, x^n/x gives x^(n-1), and proportional
    exponents give a single power where the branch allows it.
    """
    if not value.is_Mul or not value.is_commutative:
        return value
    apart = context.exponential is Direction.EXPAND
    kinds = (RealPower,) if apart else (sp.Pow, sp.exp, RealPower)
    if not any(isinstance(f, kinds) for f in value.args):
        return value

    def joined(product: sp.Mul) -> sp.Expr:
        if context.exponential is Direction.COLLECT and any(
            isinstance(f, sp.exp) for f in product.args
        ):
            terms, rest = [], []
            for factor in product.args:
                if isinstance(factor, sp.exp):
                    terms.append(factor.args[0])
                elif factor.is_Pow and not factor.exp.is_number and positive(factor.base):
                    terms.append(factor.exp * sp.log(factor.base))
                else:
                    rest.append(factor)
            if len(terms) > 1:
                return sp.Mul(*rest, sp.exp(sp.Add(*terms)))
        return _joined_power_product(product, context.branch, apart)

    return bounded(value, joined)


def _common_exponents(product: sp.Expr, branch: Branch) -> sp.Expr:
    """Combine proportional exponents when multiplying bases preserves the phase.

    With a nonintegral common exponent, positive factors can scale one
    arbitrary base raised to that same exponent. Inverting or powering
    that base first could change the branch. Any drops this restriction.
    """
    groups: dict[tuple[int, sp.Expr], list[sp.Pow]] = {}
    factors = []
    roots = Roots(whatever=branch is Branch.ANY)
    for factor in sp.Mul.make_args(product):
        # Roots owns fractional powers.
        if not factor.is_Pow or factor.exp.is_Rational:
            factors.append(factor)
            continue
        number, term = factor.exp.as_coeff_Mul(rational=True)
        groups.setdefault((number.q, term), []).append(factor)
    for (denominator, term), group in groups.items():
        if len(group) < 2:
            factors.extend(group)
            continue
        powers = [(f.base, f.exp.as_coeff_Mul(rational=True)[0].p) for f in group]
        # Form (x*y)^(2*k) directly. Forming (x^2)^k even temporarily
        # would let Sympy choose ABS(x) on the real line.
        common = gcd(*(p for _, p in powers))
        if not common:
            factors.extend(group)
            continue
        if all(p < 0 for _, p in powers):
            common = -common
        exponent = sp.Rational(common, denominator) * term
        if branch is not Branch.ANY and not exponent.is_integer:
            unknown = [p for b, p in powers if not positive(b)]
            if unknown and unknown != [common]:
                factors.extend(group)
                continue
        scaled = [(b, sp.Integer(p // common)) for b, p in powers]
        bits = sum(
            abs(n) * max(abs(b.p).bit_length(), b.q.bit_length())
            for b, n in scaled if b.is_Rational
        )
        if bits > BASE_BITS or any(explodes(b, n) for b, n in scaled):
            factors.extend(group)
            continue
        base = sp.Mul(*(b**n for b, n in scaled))
        candidate = base**exponent
        # Never construct a base the root writer immediately splits,
        # e.g. (12*x^2)^k into 12^k*x^(2*k) on Branch Any.
        if candidate.is_Pow and roots.root(*candidate.args) != candidate:
            factors.extend(group)
        else:
            factors.append(candidate)
    return sp.Mul(*factors)


def _joined_power_product(
    product: sp.Mul, branch: Branch, apart: bool = False
) -> sp.Expr:
    """Add exponents only for identical bases, then consider a common exponent.

    Opposite bases are distinct. The quotient x^a/(-x)^a at x = -1
    is (-1)^a, whereas at x = 1 it is (-1)^(-a).
    Likewise exp(i*pi/7) must stay an exponential on the real branch,
    where (-1)^(1/7) would designate the real seventh root.
    """
    coefficient, other = product.as_coeff_Mul(rational=True)
    parts = []
    real = {}
    for f in sp.Mul.make_args(other):
        if isinstance(f, RealPower):
            real.setdefault(f.base, []).append(f.exp)
        else:
            pair = primitive_power(f) if isinstance(f, (sp.Pow, sp.exp)) else (f, sp.S.One)
            parts.append((f, pair))
    bases = set(real)
    if not apart:
        bases.update(b for _, (b, e) in parts if not e.is_Rational)
    if not bases:
        return product
    groups: dict[sp.Expr, list[sp.Expr]] = {}
    rest = []
    for factor, (base, exponent) in parts:
        # An evaluated phase belongs to the coefficient, including in I*I^n.
        if base in bases and factor is not sp.I:
            groups.setdefault(base, []).append(exponent)
        else:
            rest.append(factor)
    combined = []
    for base, exponents in real.items():
        # Signed odd powers share a sheet. A power still awaiting
        # substitution can absorb only integer shifts.
        ordinary = groups.get(base, ())
        shifts = [e for e in ordinary if e.is_integer]
        groups[base] = [e for e in ordinary if not e.is_integer]
        signed, pending = sp.sift(exponents, lambda e: e.is_Rational, binary=True)
        total = sp.Add(*shifts, *signed)
        if total.is_Integer and len(pending) == 1:
            combined.append(RealPower(base, total + pending[0]))
        else:
            combined.append(RealPower(base, total))
            combined.extend(RealPower(base, e) for e in pending)
    if apart:
        return sp.Mul(coefficient, *rest, *combined, *(
            b**e for b, exponents in groups.items() for e in exponents
        ))
    for base, exponents in groups.items():
        if not exponents:
            continue
        exponent = sp.Add(*exponents)
        if explodes(base, exponent):
            return product
        combined.append(base**exponent)
    joined = sp.Mul(*combined)
    if joined.is_Mul:
        joined = _common_exponents(joined, branch)
    return sp.Mul(coefficient, *rest, joined)
