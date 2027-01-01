"""One scalar region, from its operands to its chosen worksheet form.

The builder supplies completed operands. The arithmetic writer names
them for the duration of a calculation. Phases enter rectangular
arithmetic in the same coordinates as explicit circular waves.
A change of basis produces new arithmetic over the same names, which
the writer collects before returning it to the value constructors.
Callers supplying raw operands also supply their argument constructor
and use the arithmetic view alone.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import sympy as sp

from rederive.engine import sealing, trigonometry
from rederive.engine.context import Context
from rederive.engine.coordinates import reduced_fraction
from rederive.engine.exponentials import exponent_terms
from rederive.engine.generators import is_kernel, kernel_names, rational_gcd
from rederive.engine.logarithms import LogView
from rederive.engine.normal import arithmetic_in, normal_form_in
from rederive.engine.reach import manageable
from rederive.engine.rewriting import forced

__all__ = ["scalar_form"]


def scalar_form(
    value: sp.Basic,
    context: Context,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
    *,
    constructed: bool = False,
) -> sp.Basic:
    """Collect, choose a basis and read out the resulting coefficients.

    The basis depends only on the collected arithmetic. A change of
    frequency can move a product to the constant column, where it can
    join another logarithm. Keep all logarithm columns live until that point.
    """
    prepare = None if constructed else finish or partial(normal_form_in, context=context)
    writer = arithmetic_in(context, prepare)

    def collect(factors: sp.Basic) -> sp.Basic:
        if not constructed or not factors.has(sp.I, sp.sin, sp.cos, sp.tan):
            return compute(factors)
        factors = trigonometry.rectangular_phases(factors, context)
        if not manageable(factors):
            return compute(factors)
        symbolic, restore = _numeric_waves(factors)
        if not restore:
            return compute(factors)
        result = compute(symbolic)
        if factors.has(sp.I) and (factors.is_number or result.is_Add):
            # Substitution can leave opposite fractions with different
            # Laurent origins. Cancel them before restoring constants.
            result = writer.finished(reduced_fraction(result))
        return result.xreplace(restore)

    def compute(factors: sp.Basic) -> sp.Basic:
        collected = writer.finished(factors)
        if not constructed or not trigonometry.involves_waves(collected):
            return collected
        reach = sealing.Seal({sealing.REACH})
        choose = partial(trigonometry.region, context=context, calls=writer.calls)
        chosen = forced(reach.sealed(collected), choose)
        chosen = reach.restored(chosen, "choosing a basis")
        result = collected if chosen == collected else writer.finished(chosen)
        if result.has(sp.I) and result.has(sp.exp) and manageable(result):
            return _signed_products(result)
        return result

    if not value.has(sp.log):
        return collect(value)

    # Even with constructed operands, a split or join may introduce
    # a new argument. Its arithmetic gets a region of its own.
    new_argument = finish or partial(scalar_form, context=context)
    logs = LogView(context, writer.calls, new_argument)
    factors = logs.lower(value, prepare)
    return logs.write(collect(factors))


def _signed_products(value: sp.Expr) -> sp.Expr:
    """Choose the sign of a bracket before that of the enclosing product."""
    if is_kernel(value, rational=True):
        return value
    if value.is_Pow:
        base = _signed_products(value.base)
        if base.is_Add and base.could_extract_minus_sign():
            return (-1)**value.exp * (-base)**value.exp
        return base**value.exp
    terms = [_signed_products(term) for term in value.args]
    if value.is_Add:
        return sp.Add(*terms)
    sign = 1
    for i, term in enumerate(terms):
        if term.is_Add and term.could_extract_minus_sign():
            terms[i] = -term
            sign = -sign
    return sp.Mul(sign, *terms)


def _numeric_waves(value: sp.Expr) -> tuple[sp.Expr, dict[sp.Expr, sp.Expr]]:
    """Give numeric waves the same frequency relations as symbolic waves.

    Use a common step for rational multiples of each angle and each
    real exponent. Thus sin(1) and sin(1/2) are harmonics, and exp(pi/3)
    and exp(-pi/3) are opposite powers of one positive number. Rational
    turns keep their exact trigonometric values. A numeric offset inside
    an angle sum shares the step of a standalone wave at that angle.
    """
    leaves = kernel_names([value], rational=True)
    groups = {}
    angles = {}
    for leaf in leaves:
        exponential = leaf is sp.E or isinstance(leaf, sp.exp)
        if not (exponential or isinstance(leaf, (sp.sin, sp.cos, sp.tan))):
            continue
        argument = sp.S.One if leaf is sp.E else leaf.args[0]
        # Read offsets in products too. The factored (x+1)*(y+1)
        # and x*y+x+y+1 must contribute exactly the same unit.
        terms = (argument,) if exponential else exponent_terms(argument)
        if not exponential:
            angles[leaf] = sp.Add(*terms)
        for term in terms:
            if not (term.is_number and term.is_real):
                continue
            if not exponential and (term / sp.pi).is_Rational:
                continue
            coefficient, base = term.as_coeff_Mul()
            if coefficient.is_Rational and coefficient:
                groups.setdefault((exponential, base), {})[leaf, term] = coefficient
    # Rectangular division needs the axes even for a single numeric
    # wave. Real arithmetic only needs them to relate harmonics.
    # Include amplitudes so they cancel along with their harmonics.
    if not groups or not value.has(sp.I) and all(
        len(set(terms.values())) == 1 for terms in groups.values()
    ):
        return value, {}
    # Protect any identical calls inside opaque operands.
    changes = {k: k for k in leaves}
    restore = {}
    for (exponential, base), terms in groups.items():
        step = rational_gcd(list(terms.values()))
        unit = sp.Dummy(positive=True) if exponential else sp.Dummy(real=True)
        restore[unit] = sp.exp(step * base) if exponential else step * base
        for (leaf, term), coefficient in terms.items():
            n = coefficient / step
            if exponential:
                changes[leaf] = unit**n
            else:
                angles[leaf] += n * unit - term
    if any(not exponential for exponential, _ in groups):
        for leaf, angle in angles.items():
            changes[leaf] = leaf.func(angle)
    return value.xreplace(changes), restore
