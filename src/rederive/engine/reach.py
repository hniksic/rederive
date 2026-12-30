"""How large a power grows, and the bounds past which the engine does not build it.

Sympy evaluates a power of a rational number on construction, and multiplying out, and
every sympy routine that works on polynomials (a gcd, `cancel`, `factor`, building a
`Poly`), first expands what it is given, inside function arguments too. A power with a
large exponent then becomes a number or a polynomial too large to build: `10^10^10`
would be ten billion digits, and `(x + 1)^(10^400)` would have more terms than there
are atoms in the universe. So a step that would build one asks first whether it is within
reach, and leaves the expression as written where it isn't.
"""

from __future__ import annotations

import sympy as sp
from sympy.core.cache import cacheit

__all__ = [
    "EXPANSION",
    "POWER_BITS",
    "POWER_DIGITS",
    "digits",
    "expanded_terms",
    "expands_within_reach",
    "explodes",
    "manageable",
    "operation_count",
]

#: Maximum number of terms in an expansion the engine builds where it was not asked to
#: multiply out. Derive writes `(v + w + x + y + z)^60 + 1` about `x` instantly, as
#: sixty-one powers of `x`, and freezing makes it equally cheap in the normal form. This
#: guards against expansions freezing doesn't shrink (a dozen squared binomials in the
#: generator give half a million terms) and gcds of numerators nobody asked to expand.
#: The largest expansion in the corpus is 120 terms, two orders of magnitude below this.
EXPANSION = 20_000


@cacheit
def operation_count(expression: sp.Basic) -> int:
    """Share the cost of sizing an expression across bounds and form comparisons."""
    return sp.count_ops(expression)


def manageable(
    expression: sp.Basic, *, nodes: int = 1000, power: int = 2048, bits: int = 8192
) -> bool:
    """Screen optional symbolic searches before expanding or building a dense Poly.

    A monomial can have just one term but require a coefficient array as long as
    its degree. A large root order can likewise determine a field's degree.
    Only count up to the node limit, including repeated occurrences.
    """
    for index, part in enumerate(sp.preorder_traversal(expression)):
        if index >= nodes:
            return False
        if isinstance(part, sp.Rational):
            if max(part.p.bit_length(), part.q.bit_length()) > bits:
                return False
        elif isinstance(part, sp.Pow) and isinstance(part.exp, sp.Rational):
            if max(abs(part.exp.p), part.exp.q) > power:
                return False
    return expands_within_reach(expression)


def expands_within_reach(expression: sp.Basic) -> bool:
    """Whether `expression` multiplied out has few enough terms to build, by the bound
    `EXPANSION`."""
    return expanded_terms(expression) <= EXPANSION


def expanded_terms(expression: sp.Basic) -> int:
    """An upper bound on the number of terms in `expression` multiplied out, or more
    than `EXPANSION` if a part of it multiplied out would have more.

    Terms that would collect are counted separately, which errs on the safe side. A
    call, or a power with an exponent other than an integer, is one term, unless its
    arguments are past reach: multiplying out reaches inside them. The count is capped
    at `_CEILING` so that nested powers can't make estimating expensive.
    """
    if not expression.args:
        return 1
    if isinstance(expression, sp.Add):
        total = 0
        for term in expression.args:
            total += expanded_terms(term)
            if total >= _CEILING:
                return _CEILING
        return total
    if isinstance(expression, sp.Mul):
        total = 1
        for factor in expression.args:
            total *= expanded_terms(factor)
            if total >= _CEILING:
                return _CEILING
        return total
    if isinstance(expression, sp.Pow) and expression.exp.is_Integer:
        return _power_terms(expression)
    if any(
        isinstance(argument, sp.Basic) and expanded_terms(argument) > EXPANSION
        for argument in expression.args
    ):
        return _CEILING
    return 1


#: The cap on `expanded_terms`, one past `EXPANSION`.
_CEILING = EXPANSION + 1


def _power_terms(power: sp.Pow) -> int:
    """The number of terms in an integer power of a sum, or one if it isn't one.

    `(u_1 + ... + u_k)^n` has `C(n + k - 1, k - 1)` terms, computed as a running
    product so it can stop as soon as it passes the limit. After `i` steps the product
    is `C(n + i, i)`, an integer, so each division is exact. A negative power counts
    as the positive one: multiplying out expands a denominator too, and putting a sum
    over one denominator multiplies the other terms by it.
    """
    terms = expanded_terms(power.base)
    if terms <= 1 or power.exp == 0:
        return 1
    exponent = abs(int(power.exp))
    count = 1
    for index in range(1, terms):
        count = count * (exponent + index) // index
        if count > EXPANSION:
            return _CEILING
    return count


#: Largest number, in bits, a power may build: 16 megabits, about five million decimal
#: digits. Generous so it never fires on legitimate work (`2^1000000` is under it), but
#: far below what makes a machine swap.
POWER_BITS = 1 << 24


def explodes(base: sp.Basic, exponent: sp.Basic) -> bool:
    """Whether `base^exponent` evaluates to a number too big to build.

    Sympy evaluates `Integer**Integer` on construction, so this must be checked first:
    `10^10^10` would be ten billion digits, and an OOM kill would take the worksheet
    with it. As with anything Derive can't do, the expression comes back as written,
    an inert power that prints and saves as `10^10^10`. Sympy also raises each factor
    of a product to the power, and the base of a power of a number to the product of
    the exponents, so the numbers inside those count: `(2*x)^(10^20)` is
    `2^(10^20)*x^(10^20)`, and `SQRT(2)^(10^20)` is `2^(5*10^19)`.

    Only exact rationals are checked; float powers cost only the working precision, and
    symbolic ones aren't built as numbers.
    """
    # Check by class rather than assumptions, since the base may be a matrix.
    if not isinstance(exponent, sp.Rational):
        return False
    if isinstance(base, sp.Mul):
        return any(explodes(factor, exponent) for factor in base.args)
    if isinstance(base, sp.Pow) and isinstance(base.exp, sp.Rational):
        return explodes(base.base, base.exp * exponent)
    if not isinstance(base, sp.Rational) or base.is_zero:
        return False
    # Unit powers cost no more than reading the parity of the exponent.
    if base == 1 or (base == -1 and exponent.is_Integer):
        return False
    bits = max(abs(base.p).bit_length(), abs(base.q).bit_length())
    if isinstance(exponent, sp.Integer):
        return bits * abs(int(exponent)) > POWER_BITS
    # SymPy issue, still in 1.15.0rc3:
    # `Rational('2.1322219996628413452')**(1/Rational('0.38562256641529'))` runs for
    # more than a minute in `Integer._eval_power`.
    # Sympy takes a root of a rational number by raising its prime factors to the
    # exponent's numerator modulo its denominator: with a denominator of 40 digits,
    # `2.13^((1/0.3856)^3)` would never be built.
    return bits * max(exponent.q, abs(exponent.p) // exponent.q) > POWER_BITS


#: The most digits the numbers of an evaluated power may have together. `(1 +
#: SQRT(2))^100` has two forty-digit numbers, `(1 + SQRT(2))^1000` two of nearly four
#: hundred, which is unreadable compared to the power.
POWER_DIGITS = 100


def digits(value: sp.Expr) -> int:
    """The digits of the rational numbers in `value`."""
    return sum(
        len(str(abs(number.p))) + len(str(number.q)) - 1
        for number in value.atoms(sp.Rational)
    )
