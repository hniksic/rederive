"""Simplifying products of a real argument with its absolute value and sign.

For real `u`, `ABS(u)`, `SIGN(u)` and `u` are related, and `folded_signs` writes a
product containing more than one of them in the shortest way. For any `z`, the modulus
and phase are the parts of a logarithm, which `polar_logarithms` joins.
`real_where_defined` tells whether an argument is real, as these identities need.
"""

from __future__ import annotations

import sympy as sp

__all__ = [
    "folded_product",
    "folded_signs",
    "odd_functions_of_signs",
    "polar_logarithms",
    "real_where_defined",
]


#: Indices of the `ABS(u)`, `SIGN(u)` and `u` exponents in a group. Since `ABS(u) =
#: u*SIGN(u)` and `SIGN(u)^2 = 1`, a group is fully described by these three exponents.
_ABSOLUTE, _SIGNUM, _BARE = 0, 1, 2


def folded_signs(expression: sp.Basic) -> sp.Basic:
    """`expression` with every product of a real `u`, `ABS(u)` and `SIGN(u)` folded."""
    if not expression.has(sp.Abs, sp.sign):
        # Nothing to fold, and asking each product whether its factors are real is
        # costly.
        return expression
    return expression.replace(
        lambda e: folded_product(e) is not None,
        lambda e: folded_product(e),
        simultaneous=False,
    )


def folded_product(expression: sp.Basic) -> sp.Basic | None:
    """This product with `ABS(u)`, `SIGN(u)` and `u` folded together, or None.

    For real `u`, `ABS(u)*SIGN(u)` and `ABS(u)/SIGN(u)` are `u`, `u/ABS(u)` is
    `SIGN(u)`, `u*SIGN(u)` is `ABS(u)` and `SIGN(u)^2` is `1`.

    At zero these are not strictly true: `SIGN(0)` is zero, so `ABS(u)/SIGN(u)` is
    undefined there but `u` is not. Derive removes the singularity, as with `u/u` ->
    `1`, and so does this. For non-real `z`, `SIGN(z)` is `z/|z|`, whose square isn't
    one, so arguments not known to be real are left alone.
    """
    groups, rest = _signed_powers(expression)
    if not any(_worth_folding(*exponents) for exponents in groups.values()):
        return None
    folded = [
        _shortest_spelling(argument, *exponents)
        if _worth_folding(*exponents)
        else _written(argument, *exponents)
        for argument, exponents in groups.items()
    ]
    candidate = sp.Mul(*rest, *folded)
    unfolded = sp.Mul(*rest, *(_written(u, *powers) for u, powers in groups.items()))
    return None if candidate == unfolded else candidate


def _worth_folding(absolute: int, signum: int, bare: int) -> bool:
    """Whether this group can be folded.

    A lone `ABS` or `SIGN` can't, and a bare power without either is irrelevant. A
    group with two of the three, a repeated `ABS` or `SIGN`, or a `SIGN` in the
    denominator can.
    """
    if not (absolute or signum):
        return False
    present = sum(1 for exponent in (absolute, signum, bare) if exponent)
    return present > 1 or abs(absolute) > 1 or signum not in (0, 1)


def _signed_powers(
    expression: sp.Basic,
) -> tuple[dict[sp.Basic, list[int]], list[sp.Basic]]:
    """This product's factors grouped by real argument, plus the remaining factors.

    `ABS(u)^2`, `1/SIGN(u)` and `u` all join the group of `u`, and so does `-u`, with its
    sign apart: `(5 - w)/ABS(w - 5)` is `-SIGN(w - 5)`. Factors whose argument
    sympy can't prove real, or whose exponent isn't an integer, are kept separately.

    So are intervals: `SIGN(INTERVAL(-1, 1))` is a three-point set, not a number the
    identities hold for.
    """
    groups: dict[sp.Basic, list[int]] = {}
    rest: list[sp.Basic] = []
    for factor in sp.Mul.make_args(expression):
        base, exponent = factor.as_base_exp()
        if isinstance(base, sp.Abs):
            slot, argument = _ABSOLUTE, base.args[0]
        elif isinstance(base, sp.sign):
            slot, argument = _SIGNUM, base.args[0]
        else:
            slot, argument = _BARE, base
        if (
            exponent.is_Integer
            and argument.is_extended_real
            and not argument.has(sp.AccumBounds)
        ):
            groups.setdefault(argument, [0, 0, 0])[slot] += int(exponent)
        else:
            rest.append(factor)
    for argument, (absolute, signum, bare) in list(groups.items()):
        if not (absolute or signum) and any(groups.get(-argument, ())[:2]):
            del groups[argument]
            groups[-argument][_BARE] += bare
            rest.append(sp.S.NegativeOne**bare)
    return groups, rest


def _written(argument: sp.Basic, absolute: int, signum: int, bare: int) -> sp.Basic:
    """This group as originally written."""
    return sp.Abs(argument) ** absolute * sp.sign(argument) ** signum * argument**bare


def _shortest_spelling(
    argument: sp.Basic, absolute: int, signum: int, bare: int
) -> sp.Basic:
    """The shortest way to write this group.

    Replacing an `ABS(u)` with `u` leaves a `SIGN(u)`, and two signs cancel, so the
    group is determined by its total power and sign parity. Every `k` in `ABS(u)^k *
    u^(total - k) * SIGN(u)^(parity - k)` (last exponent reduced mod 2) is equivalent,
    and the shortest is chosen. Ties go to the form as written.
    """
    total = absolute + bare
    parity = (absolute + signum) % 2
    spellings = [_written(argument, absolute, signum, bare)] + [
        sp.Abs(argument) ** count
        * argument ** (total - count)
        * sp.sign(argument) ** ((parity - count) % 2)
        for count in sorted({0, 1, absolute, total})
    ]
    return min(spellings, key=sp.count_ops)


#: Functions odd on the real line, `f(-u) = -f(u)` for every real `u`, where
#: `SIGN(u)*f(u)` is `f(ABS(u))`.
_ODD = (sp.sin, sp.tan, sp.sinh, sp.tanh, sp.atan, sp.asin, sp.asinh)


def odd_functions_of_signs(expression: sp.Basic) -> sp.Basic:
    """`expression` with each product of `SIGN(u)` and an odd function of the real `u`
    written as the function of `ABS(u)`: `ATAN(x)*SIGN(x)` is `ATAN(ABS(x))`, as Derive
    6.10 gives it.

    For a positive `u` both are `f(u)`, for a negative one both are `-f(-u)`, and at
    zero both are 0. A `u` not known to be real is left alone: `SIGN(z)` is `z/ABS(z)`.
    """
    if not expression.has(sp.sign):
        return expression

    def joined(product: sp.Mul) -> sp.Basic:
        factors = list(product.args)
        for index, factor in enumerate(factors):
            if not isinstance(factor, sp.sign):
                continue
            argument = factor.args[0]
            partner = next(
                (
                    place
                    for place, other in enumerate(factors)
                    if isinstance(other, _ODD) and other.args == (argument,)
                ),
                None,
            )
            if partner is None or not argument.is_extended_real:
                continue
            factors[partner] = factors[partner].func(sp.Abs(argument))
            factors[index] = sp.S.One
        return sp.Mul(*factors)

    return expression.replace(
        lambda e: e.is_Mul and any(isinstance(f, sp.sign) for f in e.args), joined
    )


def polar_logarithms(expression: sp.Basic) -> sp.Basic:
    """Join the parts of a logarithm: `LN(ABS(z)) + #i*PHASE(z)` is `LN(z)`.

    This is the principal logarithm's definition, so it holds for every nonzero `z`, and
    with any common factor: `c*LN(ABS(z)) + c*#i*PHASE(z)` is `c*LN(z)`, and
    `c*LN(ABS(z)) + c*#i*PHASE(-z)` is `c*LN(-z)`. Sympy's
    `solveset` writes the logarithm in the split form, as in the solution of `#e^y = x`.
    """

    def joined(total: sp.Add) -> sp.Basic:
        terms = list(total.args)
        changed = False
        for term in total.args:
            if term not in terms:
                continue
            for factor in sp.Mul.make_args(term):
                if not isinstance(factor, sp.log) or not isinstance(
                    factor.args[0], sp.Abs
                ):
                    continue
                argument = factor.args[0].args[0]
                coefficient = term / factor
                # `ABS(z)` is `ABS(-z)`, so the phase may be of either.
                partners = [
                    (phased, sp.I * coefficient * sp.arg(phased))
                    for phased in (argument, -argument)
                ]
                found = next((pair for pair in partners if pair[1] in terms), None)
                if found is not None:
                    phased, partner = found
                    terms.remove(term)
                    terms.remove(partner)
                    terms.append(coefficient * sp.log(phased))
                    changed = True
                    break
        return sp.Add(*terms) if changed else total

    if not (expression.has(sp.arg) and expression.has(sp.Abs)):
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Add), joined)


def real_where_defined(argument: sp.Basic) -> bool:
    """Whether `argument` is proved real wherever it is defined.

    Sympy won't say so of `1/x` or `x/y`, which are infinite where the denominator
    vanishes, but what holds the argument (an arc, the logarithm of its square) is
    undefined there anyway. So sums, products and rational powers of parts proved real
    count, a root only where its value is real: `1/SQRT(x^2 + 1)`, not `1/SQRT(x)`. Each
    part is proved alone, a constant like any other: `(-1)^(1/3)` is not real.
    """
    if argument.is_extended_real:
        return True
    if isinstance(argument, (sp.Add, sp.Mul)):
        return all(
            isinstance(part, sp.Expr) and real_where_defined(part)
            for part in argument.args
        )
    if isinstance(argument, sp.Pow):
        base, exponent = argument.args
        if exponent.is_Integer:
            return real_where_defined(base)
        if exponent.is_Rational and exponent.is_negative:
            return bool(sp.Pow(base, -exponent).is_extended_real)
    return False
