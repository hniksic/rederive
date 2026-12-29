"""Roots, written in one form.

A root is a power to a fraction. How one is written depends on its value alone, not on
what stands beside it, and this is the only code that decides it. For a `p` that can't
be negative, `SQRT(p*u)` is `SQRT(p)*SQRT(u)` whatever `u` is, as `LN(p*u)` is `LN(p) +
LN(u)` for a positive `p`. The choices:

* *Split.* Every factor of a radicand proved positive, or known to sympy not to be
  negative, comes out as a root of its own, and so do the content of a sum and the factors
  of its denominator: `SQRT(3*x^2 - 3)` is `SQRT(3)*SQRT(x^2 - 1)` and `SQRT(x/4 + 1)` is
  `SQRT(x + 4)/2`.
* *Powers.* An even power of a real factor comes out as a power of `ABS`, and of an odd
  power as much as the root takes whole: `SQRT(x^3 + x^2)` is `ABS(x)*SQRT(x + 1)`, and
  `SQRT(x^3)` is `ABS(x)*SQRT(x)`.
* *The rest* of a radicand has unknown sign and is one radicand, a polynomial or a
  quotient of two, multiplied out: `SQRT((x - 1)*(x + 1))` is `SQRT(x^2 - 1)`. A square
  root of one proved negative is `#i` times a real root, `#i*SQRT(SQRT(5) - 1)` for
  `SQRT(1 - SQRT(5))`; under another root it stays, but for its content: `(-x^2 -
  1)^(1/3)`. A complex number under a root stays as it is.
* *Branch facts.* Two square roots of radicands of unknown sign in a product are written
  over one radicand where their ratio has a proved sign: `SQRT(x)*SQRT(1/x)` is `SIGN(x)`
  and `SQRT(x)*SQRT(-x)` is `#i*ABS(x)`. They are joined where the joined root is proved
  to have the same value, as the radicands are never both negative: `SQRT(s)*SQRT(1 -
  1/s)` is `SQRT(s - 1)`. No others are joined: `SQRT(x - 1)*SQRT(x + 1)` is `-SQRT(x^2 -
  1)` below -1, and `SQRT(x^2 + 1)*SQRT(x^2 + 2)` is what the split makes of its product.
* *Collect.* The exponents of one base add up, as sympy adds them when it multiplies, a
  radicand having one spelling, and so do those of a radicand and its negative:
  `z*SQRT(-z)` is `-(-z)^(3/2)`. A quotient under a root below the line takes in its own
  numerator above the line, or denominator below it, so that the root comes above it:
  `(x + a)/SQRT((x + a)/a)` is `a*SQRT((x + a)/a)`.

A point where the answer is defined and the input was not is a removable singularity, as
`x/x` is 1.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import combinations
from math import gcd, lcm, prod
from typing import NamedTuple

import sympy as sp

from rederive.engine import positivity, reach
from rederive.engine.branches import RealPower
from rederive.engine.expanding import _BOUND
from rederive.engine.generators import multiplied_out, operands, with_kernel_symbols
from rederive.engine.reach import expanded_terms, expands_within_reach
from rederive.engine.signs import real_where_defined
from rederive.engine.surds import power_of_unit
from rederive.engine.to_sympy import replaced_in

__all__ = [
    "Roots",
    "contents_joined",
    "field_degree",
    "is_root",
    "radicals",
    "root_order",
    "roots_joined",
    "joined_product",
    "with_generators",
    "with_root_symbols",
]

#: The most terms a sum may have, multiplied out, for its factors to be sought, and the
#: highest degree. The radicands of worksheets are small, and factoring larger ones is
#: wasted effort. What stays under a root is multiplied out to as many terms at most.
_TERMS = 24
_DEGREE = 12

#: The largest order of a root that is split. An exponent typed as a decimal, `(x/2 +
#: 1)^0.3333333333`, has an order in the billions: nothing in the radicand is a power that
#: high, and a number beside the root, `2^0.3333333333`, reads no better than in it.
_ORDER = 100

#: The largest degree of the field spanned by a radicand's numeric roots over which its
#: powers are found: two square roots, or one fourth root.
_FIELD_DEGREE = 4

#: The highest degree of a numerator or denominator whose sign `_never_both_negative`
#: works out.
_NEVER_BOTH_DEGREE = 6


class _Parts(NamedTuple):
    """A radicand taken apart: the product of `outside`, the powers whose roots come out,
    each a base that can't be negative and an integer exponent, and of `rest`."""

    outside: tuple[tuple[sp.Expr, int], ...]
    rest: sp.Expr


def _as_it_is(expression: sp.Expr) -> sp.Expr:
    return expression


class Roots:
    """Writes the roots of an expression (see the module's docstring).

    `write` writes a radicand, given multiplied out, as the caller writes any expression.
    `whatever` is Branch Any: a power comes out of a root whatever the sign of its base,
    without bars, and square roots are joined as if no radicand were negative.
    """

    def __init__(
        self, write: Callable[[sp.Expr], sp.Expr] = _as_it_is, whatever: bool = False
    ) -> None:
        self.write = write
        self.whatever = whatever
        self._taken: dict[tuple[sp.Expr, int], _Parts] = {}

    def written(self, expression: sp.Basic) -> sp.Basic:
        """`expression` with every root in it, and every product of roots, written, but
        for the operands of a head that binds a variable, which the normal form leaves
        alone too."""
        if not isinstance(expression, sp.Basic) or not any(
            map(is_root, expression.atoms(sp.Pow))
        ):
            return expression
        return self._walked(expression, {})

    def _walked(self, node: sp.Basic, done: dict[sp.Basic, sp.Basic]) -> sp.Basic:
        if node.is_Atom or isinstance(node, _BOUND):
            return node
        found = done.get(node)
        if found is not None:
            return found
        written = {
            argument: self._walked(argument, done)
            for argument in node.args
            if isinstance(argument, sp.Basic)
        }
        changed = {old: new for old, new in written.items() if new is not old}
        answer = replaced_in(node, changed) if changed else node
        if is_root(answer):
            answer = self.root(answer.base, answer.exp)
        elif answer.is_Mul:
            answer = self.product(answer)
        done[node] = answer
        return answer

    def root(self, base: sp.Expr, exponent: sp.Expr) -> sp.Expr:
        """`base^exponent`, a root, with its radicand split."""
        power = sp.Pow(base, exponent)
        if not is_root(power) or power.has(sp.Float):
            return power
        if power.exp.is_Rational and power.exp.q > _ORDER:
            return power
        if power.base.is_number and power.base.has(sp.I):
            return power
        if not power.exp.is_Rational:
            return self._symbolic_power(power)
        parts = self._apart(power.base, int(power.exp.q))
        return self._put(parts, power.exp)

    def _put(self, parts: _Parts, exponent: sp.Rational) -> sp.Expr:
        """The root to `exponent` of a radicand taken apart. A number under a root stays
        as the split left it: the normal form writes a number whole, not its parts."""

        def written(radicand: sp.Expr) -> sp.Expr:
            return radicand if radicand.is_number else self.write(radicand)

        factors = [written(base) ** (times * exponent) for base, times in parts.outside]
        return sp.Mul(*factors, written(parts.rest) ** exponent)

    def _symbolic_power(self, power: sp.Pow) -> sp.Expr:
        """A power to a symbolic exponent, whose base is taken for a power only as a
        whole: `(x^2 + 2*x + 1)^n` is `ABS(x + 1)^(2*n)`. That of a number over square
        roots is told by `surds`: `(12*SQRT(2) + 17)^n` is `(SQRT(2) + 1)^(4*n)`."""
        if power.base.is_number:
            return power_of_unit(power)
        found = _factors(power.base, 2)
        if found is None:
            return power
        number, factors = found
        common = gcd(*(times for _, times in factors)) if factors else 0
        if common < 2 or number <= 0:
            return power
        if common % 2 and not self.whatever:
            return power
        if not self.whatever and not all(base.is_extended_real for base, _ in factors):
            return power
        bars = _as_it_is if self.whatever else sp.Abs
        inner = sp.Mul(*(base ** (times // common) for base, times in factors))
        return number**power.exp * bars(self.write(inner)) ** (common * power.exp)

    def _apart(self, radicand: sp.Expr, order: int) -> _Parts:
        key = radicand, order
        found = self._taken.get(key)
        if found is None:
            found = self._taken[key] = self._split(radicand, order)
        return found

    def _split(self, radicand: sp.Expr, order: int) -> _Parts:
        """`radicand`, under a root of order `order`, taken apart."""
        found = _factors(radicand, order)
        if found is None:
            return _Parts((), radicand)
        number, factors = found
        outside: list[tuple[sp.Expr, int]] = []
        rest: list[tuple[sp.Expr, int]] = []
        if number < 0:
            rest.append((sp.S.NegativeOne, 1))
        if abs(number) != 1:
            outside.append((abs(number), 1))
        for base, times in factors:
            if _comes_out(base):
                outside.append((base, times))
            elif positivity.negative(base):
                outside.append((-base, times))
                rest.append((sp.S.NegativeOne, times))
            else:
                whole = order * (abs(times) // order) * (1 if times > 0 else -1)
                if not self.whatever:
                    if times % 2 == 0:
                        whole = times
                    if whole % 2 or not base.is_extended_real:
                        whole = 0
                if whole:
                    outside.append((base if self.whatever else sp.Abs(base), whole))
                rest.append((base, times - whole))
        left = _multiplied_out(rest)
        if left == -1 and order != 2:
            # Only a square root of a negative radicand is `#i` times a real one.
            outside, inside = sp.sift(
                outside, lambda power: power[0].is_Rational, binary=True
            )
            left = _multiplied_out([*rest, *inside])
        return _Parts(tuple(outside), left)

    # -- products -------------------------------------------------------------

    def product(self, product: sp.Expr) -> sp.Expr:
        """`product`, whose roots are written, with its square roots over one radicand, or
        joined, where that is proved to hold (see the module's docstring). Those over one
        radicand come first, whatever the order of the factors."""
        while product.is_Mul:
            roots = [
                factor
                for factor in product.args
                if _is_square_root(factor)
                and not _comes_out(factor.base)
                and real_where_defined(factor.base)
            ]
            found = next(
                (
                    (pair, joined)
                    for fact in (self._over_one_radicand, self._joined)
                    for pair in combinations(roots, 2)
                    if (joined := fact(*pair)) is not None
                ),
                None,
            )
            if found is None:
                break
            pair, joined = found
            product = sp.Mul(*(f for f in product.args if f not in pair), joined)
        return _exponents_added(product)

    def _over_one_radicand(self, first: sp.Pow, second: sp.Pow) -> sp.Expr | None:
        """The product of two powers to halves of radicands whose ratio has a proved sign,
        or None. Neither has a square factor, so only two of the same factors have such a
        ratio."""
        (x, a), (y, b) = first.args, second.args
        if x.free_symbols != y.free_symbols:
            return None
        parts = self._apart(y / x, 2)
        if parts.rest == 1:
            # `y` is `r*x` for a positive `r`.
            return x ** (a + b) * self._put(parts, b)
        if parts.rest == -1:
            # `y` is `-r*x`, and `x^a*(-x)^b` is `ABS(x)^(a + b)` times `#i^(2*b)` for a
            # positive `x` and `#i^(2*a)` for a negative one. Branch Any takes it for
            # positive.
            ratio = sp.I ** (2 * b) * self._put(_Parts(parts.outside, sp.S.One), b)
            if self.whatever:
                return ratio * x ** (a + b)
            sign = sp.sign(x) if (a - b) % 2 else sp.S.One
            return ratio * sign * sp.Abs(x) ** (a + b)
        return None

    def _joined(self, first: sp.Pow, second: sp.Pow) -> sp.Expr | None:
        """The product of two powers to halves with one root, where the radicands are
        proved never both negative, or under Branch Any in any case, or None."""
        (x, a), (y, b) = first.args, second.args
        if a < 0 < b:
            (x, a), (y, b) = (y, b), (x, a)
        if a > 0 > b:
            # `SQRT(x)/SQRT(y)` is `SQRT(x/y)` but where `x` is positive and `y` negative.
            if not (self.whatever or _never_both_negative(-x, y)):
                return None
            joined = self.root(x / y, sp.S.Half)
            return x ** (a - sp.S.Half) * y ** (b + sp.S.Half) * joined
        if not (self.whatever or _never_both_negative(x, y)):
            return None
        half = sp.S.Half if a > 0 else -sp.S.Half
        return x ** (a - half) * y ** (b - half) * self.root(x * y, half)


def _exponents_added(product: sp.Expr) -> sp.Expr:
    """`product` with the integer powers of a root's radicand, or of a part of it, that
    sympy doesn't add to the root's exponent added to it. For an integer `k`, `(-u)^k*u^e`
    is `(-1)^k*u^(e + k)`. Of a quotient `n/d` under a root below the line, `n*(n/d)^e` is
    `d*(n/d)^(e + 1)` and `(n/d)^e/d` is `(n/d)^(e + 1)/n`."""
    factors = list(sp.Mul.make_args(product))
    for place, root in enumerate(factors):
        if not (is_root(root) and root.exp.is_Rational):
            continue
        above, below = sp.fraction(root.base)
        lifted = root.exp.is_negative and not (above.is_number or below.is_number)
        for other, factor in enumerate(factors):
            base, power = factor.as_base_exp()
            if not power.is_Integer:
                continue
            added = 1
            if base == -root.base:
                factors[other], added = sp.S.NegativeOne**power, power
            elif lifted and base == above and power > 0:
                factors[other] = below * above ** (power - 1)
            elif lifted and base == below and power < 0:
                factors[other] = below ** (power + 1) / above
            else:
                continue
            factors[place] = root.base ** (root.exp + added)
            return _exponents_added(sp.Mul(*factors))
    return product


def is_root(power: sp.Basic) -> bool:
    """Whether `power` is a power to a fraction or to a symbolic exponent."""
    return (
        isinstance(power, sp.Pow)
        and not power.exp.is_Integer
        and (bool(power.exp.is_Rational) or not power.exp.is_number)
        and not power.base.is_Rational
    )


def radicals(expression: sp.Basic) -> set[sp.Basic]:
    """The roots in `expression`: powers to a fraction that isn't an integer."""
    return {
        power
        for power in expression.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer
    }


def roots_joined(expression: sp.Basic) -> sp.Basic:
    """`expression` with each product of square roots of radicands with a variable that is
    one root for every value of the variables written so, as a rule needs it that compares
    a root with its radicand: `SQRT(x^2 + 1)*SQRT(x^2 - 1)`, which the split makes of
    `SQRT(x^4 - 1)`."""
    return expression.replace(lambda e: isinstance(e, sp.Mul), joined_product)


def joined_product(product: sp.Basic) -> sp.Basic:
    """Join compatible square roots at this product, leaving calls opaque."""
    if not product.is_Mul:
        return product
    for sign in (1, -1):
        roots = [
            factor
            for factor in product.args
            if _is_square_root(factor) and factor.exp == sign * sp.S.Half
        ]
        unknown = [root for root in roots if not _comes_out(root.base)]
        if len(roots) < 2 or len(unknown) > 1:
            continue
        joined = sp.Mul(*(root.base for root in roots))
        if not expands_within_reach(joined):
            continue
        radicand = multiplied_out(joined)
        rest = [factor for factor in product.args if factor not in roots]
        product = sp.Mul(*rest, sp.Pow(radicand, sign * sp.S.Half))
    return product


def contents_joined(expression: sp.Basic) -> sp.Basic:
    """`expression` with each root of a rational beside a root of a sum multiplied into
    it, as decimals show it best: `SQRT(5/2*x + 1)`, which the split writes
    `SQRT(2)*SQRT(5*x + 2)/2`, is `SQRT(2.5*x + 1)`, not `0.7071067811*SQRT(5*x + 2)`. A
    denominator beside the root goes in too, and a whole number that the root gives stays
    before it."""

    def joined(product: sp.Mul) -> sp.Basic:
        numbers, others = sp.sift(product.args, lambda f: f.is_number, binary=True)
        number = sp.Mul(*numbers)
        sign = None if number.is_Rational else positivity.sign(number)
        if not sign:
            return product
        for power in others:
            if not (is_root(power) and power.exp.is_Rational):
                continue
            factors = list(sp.Mul.make_args(power.base))
            place = next((i for i, f in enumerate(factors) if f.is_Add), None)
            content = (sign * number) ** (1 / power.exp)
            if place is None or not content.is_Rational:
                continue
            whole = sp.root(content.p, power.exp.q).as_coeff_Mul()[0]
            factors[place] = sp.expand(content / whole**power.exp.q * factors[place])
            rest = [factor for factor in others if factor is not power]
            root = sp.Pow(sp.Mul(*factors), power.exp)
            return sp.Mul(sign * whole**power.exp.p, *rest, root)
        return product

    return expression.replace(lambda e: isinstance(e, sp.Mul), joined)


def _is_square_root(factor: sp.Expr) -> bool:
    return (
        factor.is_Pow
        and bool(factor.exp.is_Rational)
        and factor.exp.q == 2
        and not factor.base.is_number
    )


def _comes_out(factor: sp.Expr) -> bool:
    """Whether a factor of a radicand comes out as a root of its own: it is proved
    positive, or sympy, which then splits the root as it builds it, knows it not to be
    negative.

    `1 + COS(x)`, proved nonnegative only here, stays: with it the radicand `(1 +
    COS(x))*(1 - COS(x))` is `SIN(x)^2`."""
    return bool(factor.is_extended_nonnegative) or positivity.positive(factor)


# -- the factors of a radicand ---------------------------------------------------


def _factors(
    radicand: sp.Expr, order: int
) -> tuple[sp.Rational, list[tuple[sp.Expr, int]]] | None:
    """`radicand` as a rational number and powers of factors to integers, a negative one
    for a factor of the denominator, or None if it can't be taken apart. Factors are
    irreducible polynomials with coprime integer coefficients where they are small enough
    to be found, so that each is written one way."""
    number = sp.S.One
    factors: dict[sp.Expr, int] = {}
    pending = [(radicand, 1)]
    while pending:
        part, times = pending.pop()
        if part.is_Rational:
            if not part:
                return None
            number *= part**times
        elif part.is_Mul:
            pending.extend((factor, times) for factor in part.args)
        elif part.is_Pow and part.exp.is_Integer:
            pending.append((part.base, times * int(part.exp)))
        elif is_root(part) and part.exp.is_Rational and part.exp < 0:
            # Below the line, a root is a factor of the denominator.
            pending.append((1 / part, -times))
        elif part.is_Add:
            above, below = _over_one_line(part)
            if below != 1:
                pending += [(above, times), (below, -times)]
                continue
            content, powers = _sum_factors(part, order)
            pending.append((content, times))
            for factor, power in powers:
                if factor.is_Add:
                    factors[factor] = factors.get(factor, 0) + times * power
                else:
                    pending.append((factor, times * power))
        else:
            factors[part] = factors.get(part, 0) + times
    return number, [(factor, times) for factor, times in factors.items() if times]


def _over_one_line(total: sp.Add) -> tuple[sp.Expr, sp.Expr]:
    """The numerator and denominator of a sum of quotients, or the sum and 1 where the
    denominator is a number, which is part of the content of the sum."""
    if not any(
        factor.is_Pow and factor.exp.could_extract_minus_sign()
        or isinstance(factor, sp.exp) and factor.args[0].could_extract_minus_sign()
        for term in total.args
        for factor in sp.Mul.make_args(term)
    ):
        return total, sp.S.One
    above, below = sp.fraction(sp.together(total))
    return (total, sp.S.One) if below.is_Rational else (above, below)


def _sum_factors(
    total: sp.Add, order: int
) -> tuple[sp.Expr, list[tuple[sp.Expr, int]]]:
    """A sum as a rational number and powers of factors: its content and the rest as one
    factor, if it isn't a polynomial in its variables, calls and constants of a size worth
    factoring."""
    content, primitive = total.primitive()
    whole = content, [(primitive, 1)]
    if total.has(sp.I) or expanded_terms(total) > _TERMS:
        return whole
    if _is_algebraic(total):
        return _signed(sp.expand(total))
    (written,), back = with_generators([total])
    found = _polynomial_factors(written, order)
    if found is None:
        return whole
    number, factors = found
    return number, [(factor.xreplace(back), times) for factor, times in factors]


def _signed(number: sp.Expr) -> tuple[sp.Expr, list[tuple[sp.Expr, int]]]:
    """An algebraic number as its content, with its sign where that is proved, and the
    rest."""
    content, primitive = number.primitive()
    if primitive.is_Add and positivity.negative(primitive):
        content, primitive = -content, -primitive
    return content, [(primitive, 1)]


def _is_algebraic(number: sp.Expr) -> bool:
    """Whether `number` is made of rationals by arithmetic and roots."""
    return bool(number.is_number) and all(
        atom.is_Rational for atom in number.atoms(sp.Atom)
    ) and not number.has(sp.Function)


def _polynomial_factors(
    total: sp.Expr, order: int
) -> tuple[sp.Expr, list[tuple[sp.Expr, int]]] | None:
    """The factors of a polynomial, or None if it isn't one with rational coefficients
    or roots of rationals in them, of a size worth factoring."""
    # Poly builds dense coefficient lists even for two terms like x^10000000 + 1.
    if not reach.manageable(total, power=_DEGREE, bits=1024):
        return None
    try:
        terms = sp.Poly(total)
    except sp.PolynomialError:
        return None
    if not terms.domain.is_QQ and not terms.domain.is_ZZ:
        return None
    if terms.total_degree() > _DEGREE or len(terms.terms()) > _TERMS:
        return None
    numbers = [generator for generator in terms.gens if generator.is_number]
    variables = [generator for generator in terms.gens if not generator.is_number]
    if numbers and variables and all(map(_is_surd, numbers)):
        if field_degree(numbers) <= _FIELD_DEGREE:
            split = _power_over_field(total, variables, order)
            if split is not None:
                root, rest = split
                return sp.S.One, [(root, order), (rest, 1)]
    number, factors = terms.factor_list()
    return number, [(factor.as_expr(), int(times)) for factor, times in factors]


def _power_over_field(
    polynomial: sp.Expr, variables: Sequence[sp.Expr], order: int
) -> tuple[sp.Expr, sp.Expr] | None:
    """`(r, s)` with `polynomial` equal to `r^order*s`, over the field the roots of
    rationals in its coefficients span, or None if `r` is a number: `3*x^2 +
    2*SQRT(3)*x*y + y^2` is `(SQRT(3)*x + y)^2`."""
    terms = sp.Poly(polynomial, *variables, extension=True)
    if not terms.domain.is_Algebraic:
        return None
    _, factors = terms.sqf_list()
    root = sp.Poly(1, *variables, domain=terms.domain)
    for factor, times in factors:
        root *= factor ** (times // order)
    if root.is_ground:
        return None
    return _plainest_split(terms, root, order)


def _plainest_split(terms: sp.Poly, root: sp.Poly, q: int) -> tuple[sp.Expr, sp.Expr]:
    """`(r, s)` with `terms` equal to `r^q*s` and `r` a multiple of `root`, the plainest
    of the multiples that have a coefficient 1, or that take in the `q`-th root of a
    positive rational `s`: `3*x^2 + 2*SQRT(3)*x*y + y^2` is `(SQRT(3)*x + y)^2`, not
    `3*(x + SQRT(3)*y/3)^2`, and `2*x^2 + 2*SQRT(2)*x + 1` is `(SQRT(2)*x + 1)^2`."""
    domain = root.domain
    splits = []
    for coefficient in root.rep.coeffs():
        multiple = root.mul_ground(domain.quo(domain.one, coefficient))
        rest = terms.exquo(multiple**q)
        splits.append((multiple, rest))
        if rest.is_ground and rest.as_expr().is_Rational and rest.as_expr() > 0:
            try:
                taken = domain.from_sympy(sp.root(rest.as_expr(), q))
            except sp.polys.polyerrors.CoercionFailed:
                continue
            splits.append((multiple.mul_ground(taken), rest.quo_ground(taken**q)))
    found = [(multiple.as_expr(), sp.expand(rest.as_expr())) for multiple, rest in splits]
    return min(found, key=_plainness)


def _plainness(split: tuple[sp.Expr, sp.Expr]) -> tuple[int, int]:
    """How plainly a root and the rest of a radicand are written: by the denominators
    of their rational coefficients, then by their operations."""
    denominators = sum(
        term.as_coeff_Mul()[0].q
        for part in split
        for term in sp.Add.make_args(part)
        if term.as_coeff_Mul()[0].is_Rational
    )
    return denominators, sum(sp.count_ops(part) for part in split)


def field_degree(numbers: Iterable[sp.Pow]) -> int:
    """A bound on the degree of the field the roots of positive rationals `numbers`
    span: each prime of their bases contributes the least common multiple of the orders
    of its roots, so that `SQRT(2)`, `SQRT(3)` and `SQRT(6)` span a field of degree 4."""
    orders: dict[int, int] = {}
    for number in numbers:
        for prime in sp.factorrat(number.base, limit=1000):
            orders[prime] = lcm(orders.get(prime, 1), number.exp.q)
    return prod(orders.values())


def _is_surd(number: sp.Expr) -> bool:
    """Whether `number` is a root of a positive rational."""
    return (
        isinstance(number, sp.Pow)
        and number.base.is_Rational
        and number.base.is_positive
        and number.exp.is_Rational
        and not number.exp.is_Integer
    )


#: The highest degree in the root that `with_root_symbols` writes a sum in: divided or
#: cancelled, it may have as many terms, as `(x - 1)/(x^(1/n) - 1)` has `n`.
_ROOT_SYMBOL_DEGREE = 24


def with_generators(
    parts: Sequence[sp.Expr],
) -> tuple[list[sp.Expr], dict[sp.Symbol, sp.Expr]]:
    """The polynomials for a factorization, gcd or division, and the map back.

    Relate powers of the same base first, while the base is still recognizable
    (including ABS). Give the remaining calls and symbolic powers one symbol each
    across all the operands, so polynomial arithmetic cannot change their arguments.
    """
    written, roots = with_root_symbols(parts)
    written, calls = with_kernel_symbols(written)
    return written, roots | calls


def with_root_symbols(
    parts: Sequence[sp.Expr], variables: bool = False
) -> tuple[list[sp.Expr], dict[sp.Symbol, sp.Expr]]:
    """`parts` with each base that stands under a root in them written over one symbol,
    and the root each symbol stands for.

    Each sheet has its own symbol for the root t = u^(1/n), n the least common
    denominator of the exponents of `u`. Then `u^(k/n)` is `t^k` and `u` itself `t^n`,
    whatever `u` is, and what is made of the powers of `u` is a rational function of `t`:
    `x + SQRT(x)` is `t^2 + t`. Nothing is assumed of the symbol, since the root of a
    negative number can be complex. A call that holds the base, `ABS(x)`, is left as it is,
    and algebraic numbers are not written so. Nor is a base in whose root a sum in `parts`
    would have a degree above `_ROOT_SYMBOL_DEGREE`.

    Two kinds of base do not stand in `parts` as themselves. A sum is a part of the sum
    around it: `x + 1 + SQRT(x + 1)` is `t^2 + t`, as the terms with one power of `t` add
    up to a multiple of `x + 1`. And sympy writes `ABS(u)^2` as `u^2`: where `u` stands in
    even powers only, they are powers of a root of `ABS(u)`.

    With `variables`, only the bases that are variables are written so."""
    orders = _root_orders(parts)
    axes = {
        (base, sheet): (sp.Dummy(getattr(base, "name", "root")), order)
        for (base, sheet), order in orders.items()
        if base.is_Symbol or not variables
    }
    if not axes:
        return list(parts), {}
    # An integer power can be written on either sheet. Prefer the
    # principal one if both are present. Fractional powers may never
    # be moved from one sheet to the other.
    symbols = {
        base: axes.get((base, sp.Pow), axis) for (base, _), axis in axes.items()
    }
    magnitudes = {
        base.args[0]: symbols[base]
        for base in symbols
        if isinstance(base, sp.Abs) and _only_squared(parts, base.args[0])
    }

    def written(node: sp.Expr) -> sp.Expr:
        base, exponent = node.args if isinstance(node, (sp.Pow, RealPower)) else (node, sp.S.One)
        if exponent.is_Rational:
            if exponent.is_Integer:
                found = symbols.get(base) or magnitudes.get(base)
            else:
                found = axes.get((base, node.func))
            if found is not None:
                symbol, order = found
                return symbol ** int(exponent * order)
        if node in symbols:
            symbol, order = symbols[node]
            return symbol**order
        if isinstance(node, sp.Mul):
            return node.func(*map(written, node.args))
        if isinstance(node, sp.Add):
            return with_bases([written(term) for term in node.args])
        if isinstance(node, sp.Pow) and exponent.is_Rational:
            return written(base) ** exponent
        return node

    def with_bases(terms: list[sp.Expr]) -> sp.Expr:
        for base, (symbol, order) in symbols.items():
            if not base.is_Add:
                continue
            coefficients: dict[sp.Expr, list[sp.Expr]] = {}
            for term in terms:
                rest, power = term.as_independent(symbol, as_Add=False)
                coefficients.setdefault(power, []).append(rest)
            terms = []
            for power, rests in coefficients.items():
                content, primitive = sp.Add(*rests).primitive()
                if primitive in (base, -base):
                    sign = 1 if primitive == base else -1
                    terms.append(sign * content * symbol**order * power)
                else:
                    terms += [rest * power for rest in rests]
        return sp.Add(*terms)

    return [written(part) for part in parts], {
        symbol: sheet(base, sp.Rational(1, order))
        for (base, sheet), (symbol, order) in axes.items()
    }


def root_order(total: sp.Expr, base: sp.Expr) -> int:
    """The least common denominator of the exponents of `base` in `total`, a sum to be
    divided out in its root, or 1 where that would have a degree above
    `_ROOT_SYMBOL_DEGREE`."""
    order = _root_orders([total]).get((base, sp.Pow), 1)
    return order if order * _degree_in(total, base) <= _ROOT_SYMBOL_DEGREE else 1


def _root_orders(parts: Sequence[sp.Expr]) -> dict[tuple[sp.Expr, type], int]:
    """Each base that `with_root_symbols` writes over its root in `parts`, with the least
    common denominator of the exponents of its powers."""
    orders: dict[tuple[sp.Expr, type], int] = {}
    for node in operands(parts):
        if not (is_root(node) or isinstance(node, RealPower)) or not node.exp.is_Rational:
            continue
        if not node.base.is_number or node.base.is_algebraic is False:
            key = node.base, node.func
            orders[key] = lcm(orders.get(key, 1), int(node.exp.q))
    return {
        key: order
        for key, order in orders.items()
        if order * max(_sum_degree(part, key[0]) for part in parts) <= _ROOT_SYMBOL_DEGREE
    }


def _sum_degree(part: sp.Expr, base: sp.Expr) -> sp.Rational:
    """The highest degree in `base`, multiplied out, of the sums `part` is a product of
    powers of: a power of `base` beside them costs nothing."""
    if part.is_Mul:
        return max(_sum_degree(factor, base) for factor in part.args)
    inner = part.as_base_exp()[0]
    return _degree_in(inner, base) if inner.is_Add else sp.S.Zero


def _degree_in(part: sp.Expr, base: sp.Expr) -> sp.Rational:
    """A bound on the degree in `base` of `part` over one denominator, the higher of the
    numerator's and the denominator's, before anything cancels."""
    above, below = _degrees(part, base)
    return max(above, _total(below))


#: The factors of a denominator, each with its power and its degree.
_Below = dict[sp.Expr, tuple[sp.Rational, sp.Rational]]


def _degrees(part: sp.Expr, base: sp.Expr) -> tuple[sp.Rational, _Below]:
    """The degree in `base` of the numerator of `part` over one denominator, and the
    denominator."""
    if part == base:
        return sp.S.One, {}
    if part.is_Add:
        terms = [_degrees(term, base) for term in part.args]
        below: _Below = {}
        for _, factors in terms:
            for factor, (power, degree) in factors.items():
                known = below.get(factor, (0, degree))[0]
                below[factor] = max(known, power), degree
        # Each numerator is multiplied by what its own denominator lacks.
        shared = _total(below)
        return max(above + shared - _total(own) for above, own in terms), below
    if part.is_Mul:
        above, below = sp.S.Zero, {}
        for factor in part.args:
            top, factors = _degrees(factor, base)
            above += top
            for inner, (power, degree) in factors.items():
                below[inner] = below.get(inner, (0, degree))[0] + power, degree
        return above, below
    if isinstance(part, (sp.Pow, RealPower)) and part.exp.is_Rational:
        above, below = _degrees(part.base, base)
        times = abs(part.exp)
        if part.exp < 0:
            return times * _total(below), {part.base: (times, above)}
        return times * above, {
            factor: (times * power, degree) for factor, (power, degree) in below.items()
        }
    return sp.S.Zero, {}


def _total(below: _Below) -> sp.Rational:
    return sp.Add(*(power * degree for power, degree in below.values()))


def _only_squared(parts: Sequence[sp.Expr], base: sp.Expr) -> bool:
    """Whether the real `base` stands in `parts`, outside their calls, in even powers
    only."""
    alone = sum(node == base for node in operands(parts))
    squared = sum(
        isinstance(node, sp.Pow) and node.base == base and bool(node.exp.is_even)
        for node in operands(parts)
    )
    return bool(base.is_extended_real) and alone == squared


def _multiplied_out(factors: list[tuple[sp.Expr, int]]) -> sp.Expr:
    """The product of `factors`, the numerator and the denominator each multiplied out
    where that is within reach. A minus goes into the numerator, or into the denominator
    where the numerator would have no positive term left."""
    minus = sum(times for base, times in factors if base is sp.S.NegativeOne) % 2
    above, below = (
        sp.Mul(*(base ** abs(times) for base, times in factors
                 if side * times > 0 and base is not sp.S.NegativeOne))
        for side in (1, -1)
    )
    sides = [
        multiplied_out(side) if expanded_terms(side) <= _TERMS else side
        for side in (above, below)
    ]
    if minus and sides[0].is_Mul:
        # Too long to multiply out: the minus goes into a factor.
        args = sp.Mul.make_args(sides[0])
        turned = next((f for f in args if f.could_extract_minus_sign()), args[0])
        sides[0] = sp.Mul(*(-f if f is turned else f for f in args))
    elif minus:
        without = all(
            not term.could_extract_minus_sign() for term in sp.Add.make_args(sides[0])
        )
        place = 1 if without and sides[1] != 1 else 0
        sides[place] = -sides[place]
    return sides[0] / sides[1]


# -- branches ----------------------------------------------------------------------


def _never_both_negative(p: sp.Expr, q: sp.Expr) -> bool:
    """Whether no real value of the variables makes `p` and `q` both negative.

    Either one never being negative settles it. Otherwise, for rational functions of
    one real variable, the sets where each is negative are found exactly and must not
    meet.
    """
    if positivity.nonnegative(p) or positivity.nonnegative(q):
        return True
    symbols = p.free_symbols | q.free_symbols
    if len(symbols) != 1:
        return False
    (symbol,) = symbols
    if not symbol.is_extended_real:
        return False
    for part in (p, q):
        if not part.is_rational_function(symbol):
            return False
        for side in sp.fraction(sp.cancel(part)):
            polynomial = sp.Poly(side, symbol)
            if not (polynomial.domain.is_QQ or polynomial.domain.is_ZZ):
                return False
            if polynomial.degree() > _NEVER_BOTH_DEGREE:
                return False
    plain = sp.Dummy(real=True)
    below = [
        sp.solve_univariate_inequality(
            sp.StrictLessThan(part.xreplace({symbol: plain}), 0),
            plain,
            relational=False,
            domain=sp.S.Reals,
        )
        for part in (p, q)
    ]
    return sp.Intersection(*below) is sp.S.EmptySet
