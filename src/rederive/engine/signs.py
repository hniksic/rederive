"""Signs, parity and absolute values at a call or arithmetic operation.

`sign_head` consumes the sign information visible to one constructor. It
recognizes the same sign underneath odd powers, increasing odd calls and
reciprocals, before a definition can replace such a call with arithmetic.

For real `u`, `ABS(u)`, `SIGN(u)` and `u` are related, and `folded_signs` writes a
product containing more than one of them in the shortest way. For any `z`, the modulus
and phase are the parts of a logarithm, which `polar_logarithm` joins.
`real_where_defined` tells whether an argument is real, as these identities need.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import sympy as sp

from rederive.engine import positivity

__all__ = [
    "PlusMinus",
    "ambiguous_product",
    "folded_product",
    "folded_signs",
    "polar_logarithm",
    "polar_logarithms",
    "real_where_defined",
    "scalar_sign",
    "scalar_step",
    "sign_head",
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

    The quotient `u/ABS(u)` excludes zero. Simplification removes this
    singularity as for `u/u`, leaving the indeterminate sign there.
    For non-real `z`, `SIGN(z)` is `z/|z|`, whose square isn't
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


#: Odd increasing functions that vanish at zero form a subset of the odd functions.
_SIGN_KEEPING = (sp.atan, sp.asinh, sp.sinh, sp.tanh, sp.erf)
_ODD = (sp.sin, sp.tan, sp.asin, *_SIGN_KEEPING)
_EVEN = (sp.cos, sp.sec, sp.cosh, sp.sech)
_Finish = Callable[[sp.Basic], sp.Basic]


class PlusMinus(sp.Function):
    """`+-u`, kept ambiguous.

    `+-u` means `s*u` where `s` is either 1 or -1. Its argument simplifies,
    but `+-1 + 1` stays a sum because the sign is unknown. Negating the argument
    leaves the possibilities unchanged, so `+-(-u)` is `+-u`. An odd power
    `(+-u)^n` is `+-(u^n)` (so `1/(+-1)` is `+-1`) and an even one is `u^n`.
    `ambiguous_product` handles products.
    """

    nargs = 1

    @classmethod
    def eval(cls, operand: sp.Basic) -> sp.Basic | None:
        if operand.is_zero:
            return sp.S.Zero
        if isinstance(operand, PlusMinus):
            return operand
        if operand.could_extract_minus_sign():
            return cls(-operand)
        return None

    def _eval_power(self, exponent: sp.Basic) -> sp.Basic | None:
        if not exponent.is_integer:
            return None
        if exponent.is_even:
            return self.args[0] ** exponent
        if exponent.is_odd:
            return PlusMinus(self.args[0] ** exponent)
        return None

    def _eval_derivative(self, symbol: sp.Basic) -> sp.Basic:
        # The unknown sign is a constant factor.
        return PlusMinus(sp.diff(self.args[0], symbol))


def ambiguous_product(product: sp.Mul) -> sp.Basic:
    """Move the factors beside an ambiguous sign under it, including
    any other ambiguous signs in this product."""
    return PlusMinus(sp.Mul(*(
        factor.args[0] if isinstance(factor, PlusMinus) else factor
        for factor in product.args
    )))


def scalar_sign(value: sp.Basic) -> sp.Basic:
    """The sign of zero is indeterminate, written as ±1.
    The sign of a nonzero complex number is `z/|z|`.

    Use the same definition for a literal number and for a number that
    appears while constructing an argument, as in SIGN(ACOS(-2)).
    An unevaluated magnitude is no improvement over SIGN.
    """
    if value.is_zero:
        return PlusMinus(sp.S.One)
    if value.is_number and value.is_extended_real is False:
        magnitude = sp.Abs(value)
        if not magnitude.has(sp.Abs):
            return value / magnitude
    return sp.sign(value)


def scalar_step(value: sp.Basic) -> sp.Basic:
    """`STEP(x)` is `SIGN(x)/2 + 1/2`.

    The sign of zero is indeterminate, so `STEP(0)` stays `SIGN(0)/2 + 1/2`.
    The value at the jump is undecided, just as `CHI` is at an interval boundary.
    """
    if value.is_zero:
        return (scalar_sign(value) + 1) / 2
    return sp.Heaviside(value, sp.Rational(1, 2))


def sign_head(node: sp.Basic, finish: _Finish = lambda arg: arg) -> sp.Basic:
    """Consume the sign or parity information at a single head."""
    if node.is_Mul:
        return _sign_product(node, finish)
    if isinstance(node, sp.sign):
        argument, sign = _sign_kernel(node.args[0], finish)
        return sign * scalar_sign(argument)
    if isinstance(node, sp.Abs):
        return _paired_signs(node, finish)
    if isinstance(node, _EVEN):
        inner = node.args[0]
        if isinstance(inner, sp.Abs) and real_where_defined(inner.args[0]):
            return node.func(inner.args[0])
    if isinstance(node, sp.Pow) and isinstance(node.base, (sp.Abs, sp.sign)):
        if (
            isinstance(node.base, sp.Abs)
            and node.exp.is_even
            and real_where_defined(node.base.args[0])
        ):
            return node.base.args[0] ** node.exp
        folded = folded_product(node)
        if folded is not None:
            return folded
    return node


def _sign_kernel(factor: sp.Basic, finish: _Finish) -> tuple[sp.Basic, int]:
    """The argument whose sign determines this sign, and its orientation.

    Follow a chain of sign-preserving heads, odd powers and reciprocals.
    Each step consumes a head or power. A real logarithm compares its
    argument to 1, so it too loses a head even when the subtraction leaves
    a sum. For real u, 1 - exp(u) has the sign opposite to that of u.
    """
    sign = 1
    while True:
        coefficient, factor = factor.as_coeff_Mul()
        if not coefficient:
            return sp.S.Zero, 1
        if coefficient.is_negative:
            sign = -sign
        if isinstance(factor, _SIGN_KEEPING):
            inner = factor.args[0]
            if not real_where_defined(inner):
                inner = finish(inner)
                if not real_where_defined(inner):
                    break
            factor = inner
        elif isinstance(factor, sp.log) and positivity.nonnegative(factor.args[0]):
            factor = factor.args[0] - 1
        elif isinstance(factor, sp.Pow):
            base, exponent = factor.args
            # A reciprocal already excludes zero. At a positive even
            # exponent the sign of a square must still distinguish zero.
            if exponent.is_extended_negative and (
                base.is_nonnegative or exponent.is_even and real_where_defined(base)
            ):
                return sp.S.One, sign
            if not (exponent.is_odd and real_where_defined(base)):
                break
            factor = base
        elif factor.is_Add and len(factor.args) == 2:
            constant, rest = factor.as_coeff_Add()
            if abs(constant) != 1:
                break
            power = -constant * rest
            if not isinstance(power, sp.exp) or not real_where_defined(power.args[0]):
                break
            sign *= -int(constant)
            factor = power.args[0]
        else:
            break
    return factor, sign


def _real_sign(argument: sp.Basic, finish: _Finish) -> tuple[sp.Basic, int] | None:
    """Compare sign kernels after finishing their arguments.

    In `ABS(x*SINH((x^3-x)/(x^2-1)))`, only the argument of SINH needs
    finishing. Finishing SINH itself would hide the fact that its sign is
    the sign of that argument. Only the remaining argument goes back to
    the constructor, never the enclosing product or call.
    """
    if argument.has(sp.AccumBounds):
        return None
    kernel, sign = _sign_kernel(argument, finish)
    finished = finish(kernel)
    if finished != kernel:
        # Cancellation may have exposed a coefficient or odd power.
        kernel, orientation = _sign_kernel(finished, finish)
        sign *= orientation
    if not real_where_defined(kernel):
        return None
    if kernel.is_Add and kernel.could_extract_minus_sign():
        return -kernel, -sign
    return kernel, sign


def _sign_product(product: sp.Mul, finish: _Finish) -> sp.Basic:
    """Use only the factors in this product and their immediate powers."""
    heads = {(f.base if f.is_Pow else f).func for f in product.args}
    if sp.conjugate in heads:
        product = _conjugate_pairs(product)
    if sp.Abs in heads:
        product = _paired_signs(product, finish)
    if sp.Abs in heads or sp.sign in heads:
        folded = folded_product(product)
        if folded is not None:
            product = folded
        if sp.sign in heads and product.is_Mul and heads.intersection(_ODD):
            return _odd_function_product(product, finish)
    return product


def _paired_signs(product: sp.Basic, finish: _Finish) -> sp.Basic:
    """Take out of each `ABS` the factors whose signs cancel or can't be negative.

    `ABS(x*ATAN(x))` is `x*ATAN(x)`, since both factors have the sign of `x`, and
    likewise `ABS(x)*ABS(SINH(x))` and `ABS(ATAN(x)/x)`. Factors are paired by their
    sign kernel; the odd one out of a group stays inside, as does anything unpaired:
    `ABS(x*y*ATAN(x))` is `x*ATAN(x)*ABS(y)`. A factor that can't be negative where it
    is defined comes out too, whatever the other factors are: `ABS(x*(COS(x) + 1))` is
    `(COS(x) + 1)*ABS(x)`, and `ABS(z/ABS(w))` is `ABS(z)/ABS(w)` for complex `z`.
    """

    inside: list[sp.Basic] = []
    outside: list[sp.Basic] = []
    for factor in sp.Mul.make_args(product):
        base, exponent = factor.as_base_exp()
        if isinstance(base, sp.Abs) and exponent in (1, -1):
            inside.extend(part**exponent for part in sp.Mul.make_args(base.args[0]))
        else:
            outside.append(factor)
    if any(part.has(sp.AccumBounds) for part in inside):
        return product
    # A factor that can't be negative wherever it is defined comes out whatever the
    # others are: `ABS(z/ABS(w)^3)` is `ABS(z)/ABS(w)^3`.
    freed, inside = sp.sift(inside, _never_negative_where_defined, binary=True)
    if len(inside) < 2:
        return sp.Mul(*outside, *freed, _magnitude(inside))
    groups: dict[sp.Basic, list[tuple[sp.Basic, int]]] = {}
    staying: list[sp.Basic] = []
    for part in inside:
        found = _real_sign(part, finish)
        if found is None:
            staying.append(part)
        else:
            kernel, sign = found
            groups.setdefault(kernel, []).append((part, sign))
    for members in groups.values():
        if len(members) % 2:
            # The odd one out; the simplest, so the bars enclose the least.
            odd = min(members, key=lambda member: sp.count_ops(member[0]))
            members.remove(odd)
            staying.append(odd[0])
        freed.extend(sign * part for part, sign in members)
    if not freed:
        return product
    return sp.Mul(*outside, *freed, _magnitude(staying))


def _magnitude(factors: list[sp.Basic]) -> sp.Basic:
    """Integer powers commute with the modulus, including inverses."""
    value = sp.Mul(*factors)
    if value.is_Pow and value.exp.is_Integer:
        return sp.Abs(value.base) ** value.exp
    return sp.Abs(value)


def _never_negative_where_defined(factor: sp.Basic) -> bool:
    """Whether `factor` is never negative where it is defined: an integer power of
    something that can't be negative, or an even one of something real, as `1/ABS(x)`
    and `1/x^2` are for real `x`."""
    if positivity.nonnegative(factor):
        return True
    base, exponent = factor.as_base_exp()
    if not exponent.is_Integer:
        return False
    return positivity.nonnegative(base) or (
        exponent.is_even and base.is_extended_real is True
    )


def _conjugate_pairs(product: sp.Mul) -> sp.Basic:
    """Replace each product of a quantity and its conjugate with its squared modulus.

    `CONJ(z)*z` is `ABS(z)^2`, and likewise for each pair in integer powers of the same
    sign: `z^2*CONJ(z)` is `z*ABS(z)^2`, and `1/(z*CONJ(z))` is `1/ABS(z)^2`.
    """

    powers = product.as_powers_dict()
    changed = False
    for base in list(powers):
        if not isinstance(base, sp.conjugate):
            continue
        plain = base.args[0]
        ours, theirs = powers.get(plain), powers[base]
        if ours is None or not (ours.is_Integer and theirs.is_Integer):
            continue
        if (ours > 0) != (theirs > 0):
            continue
        common = min(ours, theirs) if ours > 0 else max(ours, theirs)
        powers[plain] = ours - common
        powers[base] = theirs - common
        modulus = sp.Abs(plain)
        powers[modulus] = powers.get(modulus, 0) + 2 * common
        changed = True
    if not changed:
        return product
    return sp.Mul(*(base**exponent for base, exponent in powers.items()))


def _odd_function_product(product: sp.Mul, finish: _Finish) -> sp.Basic:
    """For real u and odd f, SIGN(u)*f(u) is f(ABS(u)), including at zero.

    It is enough for the arguments to have the same sign. The orientations
    also account for an opposite sign.
    """
    factors = list(product.args)
    signs = {}
    for i, factor in enumerate(factors):
        if isinstance(factor, sp.sign):
            found = _real_sign(factor.args[0], finish)
            if found is not None:
                kernel, sign = found
                signs[kernel] = i, sign
    changed = False
    for i, factor in enumerate(factors):
        if not isinstance(factor, _ODD):
            continue
        argument = factor.args[0]
        found = _real_sign(argument, finish)
        if found is not None and found[0] in signs:
            kernel, sign = found
            j, orientation = signs.pop(kernel)
            factors[i] = factor.func(sp.Abs(argument))
            factors[j] = sign * orientation
            changed = True
    return sp.Mul(*factors) if changed else product


def polar_logarithm(total: sp.Add) -> sp.Basic:
    """Join the parts of a logarithm: `LN(ABS(z)) + #i*PHASE(z)` is `LN(z)`.

    This is the principal logarithm's definition, so it holds for every nonzero `z`, and
    with any common factor: `c*LN(ABS(z)) + c*#i*PHASE(z)` is `c*LN(z)`, and
    `c*LN(ABS(z)) + c*#i*PHASE(-z)` is `c*LN(-z)`. Sympy's
    `solveset` writes the logarithm in the split form, as in the solution of `#e^y = x`.
    """

    terms = Counter(total.args)
    joined = []
    for term in total.args:
        if not terms[term]:
            continue
        factors = sp.Mul.make_args(term)
        for i, factor in enumerate(factors):
            if not isinstance(factor, sp.log) or not isinstance(factor.args[0], sp.Abs):
                continue
            argument = factor.args[0].args[0]
            coefficient = sp.Mul(*factors[:i], *factors[i + 1 :])
            # ABS(z) is ABS(-z), so the phase may be of either.
            for phased in (argument, -argument):
                partner = sp.I * coefficient * sp.arg(phased)
                if not terms[partner] or partner == term:
                    continue
                terms[term] -= 1
                terms[partner] -= 1
                joined.append(coefficient * sp.log(phased))
                break
            else:
                continue
            break
    return sp.Add(*terms.elements(), *joined) if joined else total


def polar_logarithms(expression: sp.Basic) -> sp.Basic:
    """Read the split logarithms returned by a solver."""
    if not (expression.has(sp.arg) and expression.has(sp.Abs)):
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Add), polar_logarithm)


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
    if isinstance(argument, sp.log):
        return positivity.nonnegative(argument.args[0])
    if isinstance(argument, (sp.Add, sp.Mul, sp.atan2)):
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
