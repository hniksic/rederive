"""Sums of logarithms, written in one normal form.

A sum's logarithms are taken apart, collected and joined again (see
`logarithms_written`), so that the answer is a function of what the logarithms add up to
and not of how the sum was written, and a second Simplify leaves it as it is. Simplify's
three logarithm directions are policies of the join; the solver writes its answers with
the same code.

`_small_rational` and `_small_power` bound the powers the join builds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations
from math import gcd, lcm, prod
from typing import NamedTuple

import sympy as sp

from rederive.engine import budget, positivity
from rederive.engine.context import Branch, Context, Direction, Precision
from rederive.engine.normal import normal_form
from rederive.engine.ordering import ORDER_LIST
from rederive.engine.signs import real_where_defined

__all__ = ["logarithms_written"]


#: Finishes the argument of a logarithm: takes it through the whole of Simplify.
Finish = Callable[[sp.Basic], sp.Basic]


def logarithms_written(
    expression: sp.Basic, context: Context, finish: Finish | None = None
) -> sp.Basic:
    """`expression` with each sum of logarithms in it split, collected and joined again
    as the direction `context.logarithm` says, so that the answer is a function of what
    the logarithms add up to and not of how the sum was written.

    *Split.* Each argument is finished first, by `finish`, the one entry by which
    Simplify finishes an argument; without it, by this normal form alone. Every factor
    of it proved positive then comes out (see `_Logarithms.split`): `LN(2*x*SQRT(q^2 +
    1))` is `LN(x) + LN(2) + LN(q^2 + 1)/2`. What is left of an argument has unknown
    sign, and a power comes out of it where 6.2 allows (see `_extracted_power`), under
    Branch Any whatever its base and exponent.

    *Collect.* The coefficients of one base are added up, positive conjugates are taken
    together (see `_Logarithms.conjugates_paired`), and the logarithms of rationals are
    one, `k*LN(b)` with `b` no perfect power, so `3*LN(3)` and `3*LN(9)/2` are one entry.

    *Join.* As the direction says (see `_rejoined`): Auto and Collect give each
    logarithm of an argument of unknown sign the positive bases that fit, and join the
    rest among themselves; Expand joins nothing. Logarithms of two arguments of unknown
    sign are never added into one, since their principal values need not add up. Each
    argument written is finished before the logarithm around it is made, and Auto and
    Expand write a power out of it as the split takes it out: `LN(x^2)` is
    `2*LN(ABS(x))`. Collect keeps it in.

    Terms that are a logarithm times one same factor free of logarithms are taken
    together: `x*LN(2) + x*LN(3)` is `x*LN(6)`, while `LN(3)*x + LN(5)` stays. A
    logarithm standing alone, not in a sum, is a sum of one term: `LN(8/(SQRT(q^2 + 4)
    + q)^(5/2))` is `3*LN(2) - 5*LN(SQRT(q^2 + 4) + q)/2`. A coefficient must be a
    small rational multiple of the content (see `_small_rational`), or the term is left
    as it is.

    Where the rules before left the numbers decides nothing: a number times a sum is
    multiplied out, as sympy builds it, and a sum is taken with the rational that
    multiplies it (see `_multiplied_into_sums`). So `3*(a + LN(x)) + LN(y)` is one sum
    of logarithms, and `t*(LN(x) + 2*LN(y))/2` is collected as `t*(LN(x)/2 + LN(y))`,
    which matters to Collect, as it takes coefficients into arguments.

    Two settings besides the direction take part. A variable declared nonnegative counts
    as positive: section 6.2 states the rules for nonnegative arguments, and at zero
    both sides of each rule are the same infinity, while an undeclared `x` leaves
    `LN(x^2 - x) - LN(x)` as it is. Under Approximate a logarithm of a number is a term
    of its own, neither split nor joined: Derive approximates such logarithms as it
    goes, so `#e^(t*(LN(5) - LN(2))/3)` is `#e^(0.305430*t)`, not a power of 5/2.
    """
    if not expression.has(sp.log):
        return expression
    joining = _JOINING[context.logarithm]
    collect = context.logarithm is Direction.COLLECT
    whatever = context.branch is Branch.ANY
    approximate = context.precision is Precision.APPROXIMATE
    standing = {
        symbol: sp.Dummy(symbol.name, **{**symbol.assumptions0, "positive": True})
        for symbol in expression.free_symbols
        if isinstance(symbol, sp.Symbol) and symbol.is_nonnegative
        if not symbol.is_positive
    }
    back = {dummy: symbol for symbol, dummy in standing.items()}

    def finished(argument: sp.Basic) -> sp.Basic:
        if finish is None:
            return walked(argument, False)
        if not standing:
            return finish(argument)
        return finish(argument.xreplace(back)).xreplace(standing)

    def normal(terms: Sequence[sp.Basic], given: sp.Basic) -> sp.Basic:
        groups: dict[sp.Basic, list[tuple[sp.Rational, sp.Basic]]] = {}
        others: list[sp.Basic] = []
        for term in terms:
            found = _logarithm_term(term)
            if found is None or (approximate and found[2].is_number):
                others.append(term)
            else:
                cofactor, coefficient, argument = found
                groups.setdefault(cofactor, []).append((coefficient, argument))
        if not groups:
            return given
        written = []
        for cofactor, logs in groups.items():
            if len(logs) == 1 and logs[0][1].is_Symbol and not collect:
                written.append(cofactor * logs[0][0] * sp.log(logs[0][1]))
                continue
            content = _rational_content([coefficient for coefficient, _ in logs])
            small = [_small_rational(coefficient / content) for coefficient, _ in logs]
            others.extend(
                cofactor * coefficient * sp.log(argument)
                for (coefficient, argument), kept in zip(logs, small)
                if not kept
            )
            logs = [entry for entry, kept in zip(logs, small) if kept]
            if not logs:
                continue
            sum_ = _Logarithms(whatever)
            for coefficient, argument in logs:
                if argument.is_zero or argument.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                    sum_.others.append(coefficient * sp.log(argument))
                else:
                    sum_.split(argument, coefficient)
            sum_.conjugates_paired()
            parts = _rejoined(sum_, joining, finished)
            written.extend(cofactor * part for part in parts)
        return sp.Add(*others, *written)

    def walked(node: sp.Basic, in_sum: bool) -> sp.Basic:
        """`node` with its sums of logarithms written in normal form, and itself too if
        it is a logarithmic term outside a sum: inside one, the sum takes it."""
        if node.is_Atom or not node.has(sp.log):
            return node
        if isinstance(node, sp.log):
            if len(node.args) != 1:
                return node
            argument = finished(node.args[0])
            if argument is not node.args[0]:
                node = sp.log(argument)
            if in_sum or not isinstance(node, sp.log):
                return node
            return normal([node], node)
        node = _multiplied_into_sums(node)
        term = node.is_Mul and _logarithm_term(node) is not None
        arguments = [walked(argument, node.is_Add or term) for argument in node.args]
        if any(new is not old for new, old in zip(arguments, node.args)):
            node = node.func(*arguments)
        if node.is_Add:
            return normal(node.args, node)
        if not in_sum and node.is_Mul and _logarithm_term(node) is not None:
            return normal([node], node)
        return node

    return walked(expression.xreplace(standing), False).xreplace(back)


def _multiplied_into_sums(node: sp.Basic) -> sp.Basic:
    """`node` with the rational that multiplies a sum holding a logarithm multiplied
    into it, or `node` itself. In a sum, a term that is a rational times a sum gives
    the sum's terms to it, as sympy builds such a product: `LN(y) + 3*(a + LN(x))` has
    the terms `3*a` and `3*LN(x)`. In a product, the rational coefficient goes into its
    one factor holding a logarithm, where that is a sum, as the normal form writes it:
    `t*(LN(x) + 2*LN(y))/2` is `t*(LN(x)/2 + LN(y))`."""
    if node.is_Mul:
        coefficient, rest = node.as_coeff_Mul()
        if not coefficient.is_Rational or coefficient == 1:
            return node
        factors = sp.Mul.make_args(rest)
        holding = [factor for factor in factors if factor.has(sp.log)]
        if len(holding) != 1 or not holding[0].is_Add:
            return node
        spread = sp.Add(*(coefficient * term for term in holding[0].args))
        return sp.Mul(*(spread if factor is holding[0] else factor for factor in factors))
    if not node.is_Add:
        return node
    terms, changed = [], False
    for term in node.args:
        coefficient, rest = term.as_coeff_Mul()
        if (
            coefficient.is_Rational
            and coefficient != 1
            and rest.is_Add
            and rest.has(sp.log)
        ):
            terms.extend(coefficient * part for part in rest.args)
            changed = True
        else:
            terms.append(term)
    return sp.Add(*terms) if changed else node


class _Joining(NamedTuple):
    """How a direction joins the logarithms the split left (see `_rejoined`):
    `joins` is off for Expand, which joins nothing, `fractions` is on for Collect,
    which takes any rational power into an argument, where Auto takes whole ones, and
    `powers` is off for Collect, which leaves a power in an argument written, where
    Auto and Expand take it out as the split does."""

    joins: bool
    fractions: bool
    powers: bool


_JOINING = {
    Direction.AUTO: _Joining(joins=True, fractions=False, powers=True),
    Direction.COLLECT: _Joining(joins=True, fractions=True, powers=False),
    Direction.EXPAND: _Joining(joins=False, fractions=False, powers=True),
}


#: The most terms a part may have, multiplied out, to be paired with its conjugate, and
#: the most such parts, logarithms in a sum or factors in a product, among which pairs
#: are sought. The conjugates this is for have two or three terms, as `SQRT(q^2 + 1) +
#: q` and `2*SQRT(q^2 + 1) - 2*q`, and come two or three together; expanding the
#: products of all pairs of many or large parts, as in a sum of logarithms of
#: polynomials, would take seconds.
_CONJUGATE_TERMS = 6
_CONJUGATE_LOGARITHMS = 8


def _conjugate_candidate(part: sp.Basic) -> bool:
    """Whether `part` could multiply with a conjugate to a number, or to fewer roots: a
    sum or a non-number, of at most `_CONJUGATE_TERMS` terms multiplied out, with a
    root or a reciprocal in it (two polynomials multiply to a number only if both are
    numbers). The tests are cheap, and nothing is multiplied out."""

    def terms(part: sp.Basic) -> int:
        """How many terms `part` has multiplied out, at most."""
        if part.is_Add:
            return len(part.args)
        if part.is_Mul:
            return prod(terms(factor) for factor in part.args)
        if part.is_Pow and part.exp.is_Integer and part.exp > 0:
            return terms(part.base) ** int(part.exp)
        return 1

    return (
        (part.is_Add or not part.is_number)
        and terms(part) <= _CONJUGATE_TERMS
        and any(
            not (power.exp.is_Integer and power.exp > 0)
            and (not power.exp.is_Integer or not power.base.is_number)
            for power in part.atoms(sp.Pow)
        )
    )


#: A multiplicity and a part, of a logarithm in a sum or a power in a product.
_Part = tuple[sp.Basic, sp.Basic]


def _conjugates_paired(
    standing: dict[int, _Part],
    accepted: Callable[[sp.Basic, _Part, _Part], bool | None],
    larger_stays: bool = False,
) -> list[_Part]:
    """The conjugates among `standing`, which maps places to a multiplicity and a part,
    taken together: where parts `u` and `v` multiply to `c`, `m` of `u` and `n` of `v`
    are `m - n` of `u` and `n` of `c`, for the `c` that `accepted` takes given the two.
    Of the two the part with fewer terms written with a minus stays, or with
    `larger_stays` the one of larger multiplicity, and then fewer minuses.

    Returns the `n` and `c` of each pair taken, and leaves the survivors in `standing`,
    each with its multiplicity so far: a survivor may take in another partner, passed
    over before, so pairs are sought again until none is left. Only parts of the same
    variables are tried, nothing among more than `_CONJUGATE_LOGARITHMS` parts, and
    each product is multiplied out once within a budget of work.
    """
    if not 2 <= len(standing) <= _CONJUGATE_LOGARITHMS:
        return []

    def rank(part: _Part) -> tuple[sp.Basic, int]:
        multiplicity, base = part
        minuses = sum(t.could_extract_minus_sign() for t in sp.Add.make_args(base))
        return (-multiplicity if larger_stays else sp.S.Zero, minuses)

    products: dict[tuple[sp.Basic, sp.Basic], sp.Basic | None] = {}

    def pair() -> tuple[int, int, sp.Basic] | None:
        for first, second in combinations(list(standing), 2):
            u, v = standing[first][1], standing[second][1]
            if u.free_symbols != v.free_symbols:
                continue
            if (u, v) not in products:
                products[u, v] = budget.within(budget.PAIRED, lambda: sp.expand(u * v))
            product = products[u, v]
            parts = standing[first], standing[second]
            if product is not None and accepted(product, *parts):
                return first, second, product
        return None

    numbers = []
    while (found := pair()) is not None:
        first, second, product = found
        (m, u), (n, v) = standing[first], standing[second]
        if rank((n, v)) < rank((m, u)):
            (m, u), (n, v) = (n, v), (m, u)
        standing[first] = (m - n, u)
        del standing[second]
        numbers.append((n, product))
    return numbers


#: The largest integer power of a number the split multiplies out (see
#: `_Logarithms._taken`). The conjugates of the logarithm rules are taken to small
#: powers; a larger power stays, a base of its own.
_NUMBER_POWER = 8

#: The largest sum in a logarithm's argument, by operation count, that the split
#: factors or puts over one denominator (see `_Logarithms._sum_taken`).
_LOG_FACTORED = 60


def _one_quotient(total: sp.Add) -> sp.Basic:
    """A sum of quotients as one quotient, where that is not longer but for a sign: `(y
    - 2)/(x + 1) + 1` is `(x + y - 1)/(x + 1)`; otherwise `total`."""
    if (
        sp.count_ops(total) > _LOG_FACTORED
        or not total.is_rational_function()
        or all(sp.fraction(term)[1].is_number for term in total.args)
    ):
        return total
    quotient = sp.factor(sp.together(total))
    # A sign taken out in front is no longer form: `(y - 2)/(x + 1) - 1` is
    # `-(x - y + 3)/(x + 1)`.
    sign = 1 if quotient.could_extract_minus_sign() else 0
    return total if sp.count_ops(quotient) > sp.count_ops(total) + sign else quotient


def _content(total: sp.Add) -> tuple[sp.Rational, sp.Basic]:
    """`(c, s)` where `total` is `c*s` for the positive rational `c` its terms'
    coefficients share, as `2*x + 2` is `2*(x + 1)`. Only the top level counts: the
    terms themselves stay as written."""
    coefficients = [term.as_coeff_Mul()[0] for term in total.args]
    if not all(coefficient.is_Rational for coefficient in coefficients):
        return sp.S.One, total
    content = sp.Rational(
        gcd(*(int(c.p) for c in coefficients)), lcm(*(int(c.q) for c in coefficients))
    )
    if content == 1:
        return content, total
    return content, sp.Add(*(term / content for term in total.args))


def _number_powers(expression: sp.Basic) -> sp.Basic:
    """`expression` with each power of a sum of numbers, to a whole exponent of at most
    `_NUMBER_POWER`, multiplied out, as the normal form writes it: `(SQRT(3) +
    SQRT(2))^2` is `2*SQRT(6) + 5`."""
    return expression.replace(
        lambda e: e.is_Pow
        and e.base.is_Add
        and e.exp.is_Integer
        and abs(e.exp) <= _NUMBER_POWER
        and not e.base.free_symbols,
        lambda e: sp.expand(e),
    )


def _polynomial_factors(total: sp.Add, degree: int) -> tuple[sp.Basic, list] | None:
    """`factor_list` of a polynomial sum of at least `degree` and at most
    `_LOG_FACTORED` operations, or None."""
    if not total.is_polynomial() or sp.count_ops(total) > _LOG_FACTORED:
        return None
    try:
        if sp.Poly(total).total_degree() < degree:
            return None
        return sp.factor_list(total)
    except sp.PolynomialError:
        return None


#: What the logarithm rules make of a sum: the logarithms of arguments of unknown sign,
#: and those of positive bases, each with its coefficient, those of positive rationals,
#: and the terms the split took out of the logarithms.
class _Logarithms:
    """The logarithms of a sum taken apart (see `logarithms_written`): `unknown` maps an
    argument of unknown sign to its coefficient, `positive` a positive base to its
    coefficient, `numbers` a positive rational to its coefficient, and `others` holds
    the terms taken out of an argument, as `u` of `#e^u`."""

    def __init__(self, whatever: bool = False) -> None:
        self.unknown: dict[sp.Basic, sp.Basic] = {}
        self.positive: dict[sp.Basic, sp.Basic] = {}
        self.numbers: dict[sp.Basic, sp.Basic] = {}
        self.others: list[sp.Basic] = []
        self.whatever = whatever

    def fresh(self) -> _Logarithms:
        """An empty collection, taken apart the same way."""
        return _Logarithms(self.whatever)

    def split(self, argument: sp.Basic, coefficient: sp.Basic) -> None:
        """Take `coefficient*LN(argument)` apart: every factor proved positive comes
        out, as a positive base or a rational, and what is left is one argument of
        unknown sign. For a positive `p`, `LN(p^e*u)` is `e*LN(p) + LN(u)` whatever `u`
        is, since multiplying by a positive number keeps the argument of `u`."""
        rest = self._taken(argument, coefficient)
        if rest == 1:
            return
        if rest.is_number:
            self.others.append(coefficient * sp.log(rest))
            return
        if positivity.positive(rest):
            self._positive(rest, coefficient)
            return
        # One entry for the forms the directions write: a power comes out as Auto and
        # Expand take it out (see `_extracted_power`), `LN(SQRT(x))` being `LN(x)/2`,
        # and an argument with bars is the square they come from, so that `LN(x^6)` and
        # `6*LN(ABS(x))` are `3*LN(x^2)`, and `LN(2*x^2)` stays one logarithm.
        extracted = _extracted_power(sp.log(rest), self.whatever)
        if extracted is not None and (found := _logarithm_term(extracted)) is not None:
            if found[0] == 1 and _small_rational(found[1]):
                rest, coefficient = found[2], coefficient * found[1]
        bars = rest.atoms(sp.Abs)
        # Not the bars of a sum, whose square the normal form would multiply out.
        if bars and rest.is_nonnegative and not any(bar.has(sp.Add) for bar in bars):
            rest, coefficient = rest**2, coefficient / 2
        _add(self.unknown, rest, coefficient)

    def _positive(self, base: sp.Basic, coefficient: sp.Basic) -> None:
        if base.is_Rational:
            _add(self.numbers, base, coefficient)
            return
        if base.is_Add:
            content, base = _content(base)
            if content != 1:
                _add(self.numbers, content, coefficient)
        _add(self.positive, base, coefficient)

    def _taken(self, part: sp.Basic, scale: sp.Basic) -> sp.Basic:
        """`part` without its positive factors, which are recorded with `scale`."""
        if part.is_Rational:
            if part > 0:
                _add(self.numbers, part, scale)
                return sp.S.One
            if part.is_negative:
                _add(self.numbers, -part, scale)
                return sp.S.NegativeOne
            return part
        if part.is_Mul:
            return sp.Mul(*(self._taken(factor, scale) for factor in part.args))
        if part.is_Pow and (expanded := _number_powers(part)) != part:
            return self._taken(expanded, scale)
        if part.is_Pow and part.exp.is_Rational:
            # `(p*u)^e` is `p^e*u^e` for a positive `p`, whatever `e` and `u` are.
            base, exponent = part.args
            return self._taken(base, scale * exponent) ** exponent
        if isinstance(part, sp.exp) and part.args[0].is_extended_real:
            # `#e^u` is positive, and `LN(#e^u)` is `u`, for a real `u`.
            self.others.append(scale * part.args[0])
            return sp.S.One
        if part.is_Add:
            return self._sum_taken(part, scale)
        if positivity.positive(part):
            self._positive(part, scale)
            return sp.S.One
        return part

    def _sum_taken(self, total: sp.Add, scale: sp.Basic) -> sp.Basic:
        """`_taken` of a sum: its numeric content comes out, and a sum of quotients is
        written as one quotient where that is no longer (see `_one_quotient`). A
        positive sum is then a base, factored where it has a repeated factor: `x^4 +
        2*x^2 + 1` is `(x^2 + 1)^2`. A sum of unknown sign is written as the product its
        terms' common factors make, or factored, where that takes a positive factor
        out or makes it a power: `x*y^2 + x` is `x*(y^2 + 1)`, whose second factor comes
        out, `x^2 + 2*x + 1` is `(x + 1)^2`, while `x^2 - x` stays. A power that is
        left comes out as the split takes it out (see `split`). A polynomial larger
        than `_LOG_FACTORED`, or linear, isn't factored.

        A term over a conjugate that multiplies with its partner to a rational is
        written over that rational, as the identities rationalize it wherever its
        neighbors make the whole shorter for it: `t^2 - 4/(SQRT(a^2 + 1) + a)` is
        `t^2 - 4*SQRT(a^2 + 1) + 4*a`."""
        over = total.replace(
            lambda e: e.is_Pow and e.exp == -1 and _conjugate(e.base) is not None,
            lambda e: _conjugate(e.base)[0] / _conjugate(e.base)[1],
        )
        if over != total:
            total = sp.expand(over, power_base=False, power_exp=False, log=False)
            if not total.is_Add:
                return self._taken(total, scale)
        # In the normal form, as the answer will have it: a sum the rewrites leave as
        # `x + (a^2 + a*b)/(2*a)` has the content of `x + a`.
        if any(
            factor.as_base_exp()[0].is_Add and factor.as_base_exp()[1].is_Integer
            for term in total.args
            for factor in sp.Mul.make_args(term)
        ):
            total = normal_form(total, ORDER_LIST, over_numbers=False)
            if not total.is_Add:
                return self._taken(total, scale)
        if total.is_negative:
            return -self._taken(-total, scale)
        content, primitive = _content(total)
        if content != 1:
            _add(self.numbers, content, scale)
        quotient = _one_quotient(primitive)
        if not quotient.is_Add:
            return self._taken(quotient, scale)
        positive = positivity.positive(primitive)
        # A positive polynomial with a repeated factor has a degree of 4 at least.
        factors = _polynomial_factors(primitive, 4 if positive else 2)
        repeated = factors is not None and any(power > 1 for _, power in factors[1])
        if positive:
            if repeated and all(positivity.positive(factor) for factor, _ in factors[1]):
                for factor, power in factors[1]:
                    self._positive(factor, scale * power)
            else:
                _add(self.positive, primitive, scale)
            return sp.S.One
        writings = [sp.factor_terms(primitive)]
        # A polynomial that is a power is written as one, as the split takes it.
        whole = factors is not None and gcd(*(power for _, power in factors[1])) > 1
        if factors is not None:
            number, found = factors
            writings.append(number * sp.Mul(*(factor**power for factor, power in found)))
        for written in writings:
            if written.is_Add:
                continue
            saved = (dict(self.positive), dict(self.numbers), list(self.others))
            rest = self._taken(written, scale)
            if self.positive != saved[0] or (written is writings[-1] and whole):
                return rest
            self.positive, self.numbers, self.others = saved
        return primitive

    def conjugates_paired(self) -> None:
        """Positive bases that are conjugates taken together: where `u*v` is `c`,
        `m*LN(u) + n*LN(v)` is `(m - n)*LN(u) + n*LN(c)` (see `_conjugates_paired`),
        and `c`, positive, is split in turn. A product may be a positive number, or,
        where both have roots, any expression free of them: `(SQRT(q^2 + 2) +
        1)*(SQRT(q^2 + 2) - 1)` is `q^2 + 1`. Then a base left alone whose conjugate
        has fewer terms written with a minus, and multiplies with it to 1, is written
        over it: `LN(SQRT(q^2 + 1) - q)` is `-LN(SQRT(q^2 + 1) + q)`."""
        bases = sorted(
            (
                base
                for base, coefficient in self.positive.items()
                if coefficient != 0 and _conjugate_candidate(base)
            ),
            key=sp.default_sort_key,
        )

        def accepted(product: sp.Basic, first: _Part, second: _Part) -> bool:
            if product.is_number:
                return product.is_Rational
            return (
                not _has_root(product)
                and _has_root(first[1])
                and _has_root(second[1])
            )

        standing = {place: (self.positive[base], base) for place, base in enumerate(bases)}
        products = _conjugates_paired(standing, accepted)
        if products:
            for base in bases:
                del self.positive[base]
            for coefficient, base in standing.values():
                _add(self.positive, base, coefficient)
            for coefficient, product in products:
                rest = self._taken(product, coefficient)
                if rest != 1:
                    self._positive(rest, coefficient)
        for base in sorted(self.positive, key=sp.default_sort_key):
            coefficient = self.positive[base]
            partner = _conjugate(base) if coefficient != 0 else None
            if partner is not None and partner[1] == 1 and _minuses(partner[0]) < _minuses(
                base
            ):
                del self.positive[base]
                _add(self.positive, partner[0], -coefficient)

    def entries(self) -> int:
        """How many logarithms these are at most, joined or not: one alone has nothing
        to be joined with."""
        found = sum(c != 0 for c in (*self.unknown.values(), *self.positive.values()))
        return found + any(k != 0 and r != 1 for r, k in self.numbers.items())

    def number(self) -> tuple[sp.Rational, sp.Rational] | None:
        """The logarithms of rationals as one, `k*LN(b)` for a `b` that isn't a
        perfect power, which writes their sum one way only, or None where the power
        that joins them would be too large (see `_small_power`)."""
        numbers = [(r, k) for r, k in self.numbers.items() if k != 0 and r != 1]
        if not numbers:
            return sp.S.Zero, sp.S.One
        if not all(k.is_Rational for _, k in numbers):
            return None
        q = lcm(*(int(k.q) for _, k in numbers))
        if not all(_small_power(r, k * q) for r, k in numbers):
            return None
        value = sp.Mul(*(r ** (k * q) for r, k in numbers))
        if value == 1:
            return sp.S.Zero, sp.S.One
        base, exponent = sp.perfect_power(value) or (value, 1)
        return sp.Rational(exponent, q), sp.sympify(base)


def _add(entries: dict[sp.Basic, sp.Basic], key: sp.Basic, amount: sp.Basic) -> None:
    entries[key] = entries.get(key, sp.S.Zero) + amount


def _minuses(total: sp.Basic) -> int:
    """How many terms of `total` are written with a minus."""
    return sum(term.could_extract_minus_sign() for term in sp.Add.make_args(total))


def _conjugate(base: sp.Basic) -> tuple[sp.Basic, sp.Rational] | None:
    """`(v, c)` where `base`, a positive sum of two terms with a root, and `v`, the
    sum with one of its signs changed, multiply to a positive rational `c`."""
    if not (base.is_Add and len(base.args) == 2 and _has_root(base)):
        return None
    first, second = base.args
    product = budget.within(budget.PAIRED, lambda: sp.expand(first**2 - second**2))
    if product is None or not product.is_Rational or product == 0:
        return None
    if product > 0:
        return first - second, product
    return second - first, -product


def _has_root(expression: sp.Basic) -> bool:
    """Whether `expression` holds a root: a power to a fraction that isn't an
    integer."""
    return any(
        power.exp.is_Rational and not power.exp.is_Integer
        for power in expression.atoms(sp.Pow)
    )


def _degree(argument: sp.Basic) -> int:
    try:
        return sp.Poly(argument, *argument.free_symbols).total_degree()
    except Exception:
        return 0


def _logarithm_term(term: sp.Basic) -> tuple[sp.Basic, sp.Rational, sp.Basic] | None:
    """`(f, k, a)` where `term` is `k*f*LN(a)` for a rational `k`, an `f` free of
    logarithms and an `a` free of decimals, or None."""
    coefficient, rest = term.as_coeff_Mul()
    if not coefficient.is_Rational:
        return None
    factors = sp.Mul.make_args(rest)
    logs = [factor for factor in factors if isinstance(factor, sp.log)]
    # An approximation is no number to take apart exactly.
    if len(logs) != 1 or len(logs[0].args) != 1 or logs[0].has(sp.Float):
        return None
    cofactor = sp.Mul(*(factor for factor in factors if factor is not logs[0]))
    if cofactor.has(sp.log):
        return None
    return cofactor, coefficient, logs[0].args[0]


def _rational_content(coefficients: Sequence[sp.Rational]) -> sp.Rational:
    """The largest positive rational the `coefficients` are whole multiples of."""
    return sp.Rational(
        gcd(*(int(c.p) for c in coefficients)), lcm(*(int(c.q) for c in coefficients))
    )


def _rejoined(sum_: _Logarithms, joining: _Joining, finish: Finish) -> list[sp.Basic]:
    """The terms of a sum of logarithms taken apart, joined again as `joining` says,
    each argument written finished by `finish`.

    Each logarithm of an argument of unknown sign takes back the positive bases whose
    coefficient is a multiple of its own that the direction takes, a whole one under
    Auto: `LN(x) + LN(q^2 + 1)` is `LN(x*(q^2 + 1))`, `LN(x) + 3*LN(q^2 + 1)/2` stays,
    and `LN(x)/2 + LN(q^2 + 1)` is `LN(x*(q^2 + 1)^2)/2`. A fraction left outside would
    put a root in the argument, which the split takes out again. Collect first writes
    `k*LN(u)` as `LN(u^k)` for `k` in (-1, 1), which holds whatever `u` is, and takes any
    power of a positive base: `LN(x)/2 + LN(y^2 + 1)` is `LN(SQRT(x)*(y^2 + 1))`.

    A base goes to the argument that takes it to the lowest power, then to the one of
    highest degree, which is written first (under Collect, one of coefficient 1 first):
    `LN(x + 1) + LN(x^3 + 1) + LN(x^2 + 1)` is `LN((x^2 + 1)*(x^3 + 1)) + LN(x + 1)`.
    The bases no argument takes are joined among themselves, below.

    In an argument, a conjugate to a negative power is written as its partner's
    positive power where the two multiply to 1: `LN(x/(SQRT(q^2 + 1) - q))` is
    `LN(x*(SQRT(q^2 + 1) + q))`. Where they don't, it stays outside, since the
    identities rationalize such a quotient or not depending on what stands beside it.
    A positive number shares an argument only with other numbers, which are multiplied
    out where that is shorter: in a product with others the normal form would multiply
    it out.

    The logarithm of rationals goes into the first argument that takes it to a whole
    power, or under Collect to any small rational one, `-LN(x/27)` for `3*LN(3) -
    LN(x)` and `LN(2^(1/3)*SQRT(y))` for `LN(y)/2 + LN(2)/3`, as a fraction of at most
    `_LOG_POWER` in numerator and denominator. Into an argument that is otherwise one
    sum, which sympy multiplies it into, a fraction goes only where it leaves a term of
    coefficient 1: `LN(x + 1) + LN(2)` is `LN(2*x + 2)` and `LN(x^2 + x/2 + 1)` stays,
    while `LN(x + 1) - LN(2)` stays where Derive 6.10 gives `LN((x + 1)/2)`, which here
    would be `LN(x/2 + 1/2)`.

    The positive bases no argument takes are joined among themselves the same way,
    about the one of least coefficient, written positive unless all are negative:
    `LN(q^2 + 1)/2 + LN(q^2 + 2)/2` is `LN((q^2 + 1)*(q^2 + 2))/2`, while `3*LN(2) -
    5*LN(SQRT(q^2 + 4) + q)/2` stays. The logarithm of rationals never takes them, so a
    lone `k*LN(a)` beside other terms stays, as in Derive: `13*LN(2) - 1` is unchanged
    while `3*LN(2) + LN(5)` is `LN(40)`. Under Collect, which takes fractions, they are
    one logarithm.
    """

    def logarithm(argument: sp.Basic) -> sp.Basic:
        """The logarithm of `argument` finished, with a power out of it where the
        direction takes powers out, and the base the power leaves finished in turn."""
        found = sp.log(finish(argument))
        if joining.powers and (out := _extracted_power(found, sum_.whatever)) is not None:
            return out.xreplace(
                {log: sp.log(finish(log.args[0])) for log in out.atoms(sp.log)}
            )
        return found

    terms = list(sum_.others)
    number = sum_.number()
    if number is None:
        terms += [k * sp.log(r) for r, k in sum_.numbers.items() if k != 0]
        number = (sp.S.Zero, sp.S.One)
    weight, base = number
    unknown = [(u, k) for u, k in sum_.unknown.items() if k != 0]
    positive = sorted(
        ((p, c) for p, c in sum_.positive.items() if c != 0),
        key=lambda e: sp.default_sort_key(e[0]),
    )
    if not joining.joins:
        terms += [k * logarithm(u) for u, k in unknown]
        terms += [c * logarithm(p) for p, c in positive]
        return [*terms, weight * sp.log(base)]
    fractions = joining.fractions

    # Each argument of unknown sign `u`, with its coefficient `k`, and the base and
    # multiplicity it is written with: `k*LN(u)` is `LN(u^k)` under Collect.
    hosts = []
    for u, k in unknown:
        if fractions and -1 < k < 1:
            hosts.append((u, k, u**k, sp.S.One))
        else:
            hosts.append((u, k, u, k))
    hosts.sort(key=lambda e: (fractions and e[3] != 1, *_ranked(e[2])))

    def taken(p: sp.Basic, power: sp.Basic) -> sp.Basic | None:
        """`p^power` as a factor of an argument, or None where the direction doesn't
        take it in."""
        if not _small_rational(power) or not (power.is_Integer or fractions):
            return None
        if power > 0:
            return p**power
        partner = _conjugate(p)
        if partner is not None and partner[1] == 1:
            return partner[0] ** -power
        # A quotient by a conjugate is one the identities may rationalize, depending
        # on what stands beside it.
        return None if _conjugate_candidate(p) else p**power

    def argument(factors: list[sp.Basic], value: sp.Basic) -> sp.Basic | None:
        """The product of `factors` and the rational `value`, or None where that is a
        sum of unknown sign which a fraction, multiplied into it, leaves with no term of
        coefficient 1: `LN(x + 1) - LN(2)` stays, while `x^2 + x/2 + 1` and the
        positive `#e^x/2 + #e^(-x)/2` are written so."""
        joined = _number_powers(sp.Mul(*factors) * value)
        if not joined.is_Add:
            # In a product a fraction stays short, of numerator and denominator at
            # most `_LOG_POWER`, as `648` in `-LN(x/648)`; a longer one reads better as
            # a logarithm of its own.
            short = value.is_Integer or _small_rational(value) or not value.is_Rational
            return joined if short else None
        if value.is_Integer:
            return joined
        return joined if any(abs(t.as_coeff_Mul()[0]) == 1 for t in joined.args) else None

    def numeric(power: sp.Basic) -> sp.Basic | None:
        """The number the logarithm of rationals brings to an argument it goes into to
        `power`, a whole one or, under Collect, any small rational, or None where it
        doesn't."""
        if weight == 0 or not (power.is_Integer or fractions and _small_rational(power)):
            return None
        return base**power if _small_power(base, power) else None

    def host_term(
        place: int, members: list[tuple[sp.Basic, sp.Basic, sp.Basic]], value: sp.Basic
    ) -> sp.Basic | None:
        """The logarithm of the argument at `place` with the bases `members`, each with
        its coefficient and factor, and the rational `value`, or None where `argument`
        doesn't take them. The logarithm of a nonnegative argument is written with a
        positive coefficient, its reciprocal's."""
        u, _, written, multiplicity = hosts[place]
        joined = argument([written, *(factor for _, _, factor in members)], value)
        if joined is None:
            return None
        # Not where that puts a conjugate in a denominator, as for `taken`.
        if multiplicity < 0 and u.is_nonnegative and not any(
            _conjugate_candidate(p) for p, _, _ in members
        ):
            return -multiplicity * logarithm(1 / joined)
        return multiplicity * logarithm(joined)

    assigned: list[list[tuple[sp.Basic, sp.Basic, sp.Basic]]] = [[] for _ in hosts]
    leftover: dict[sp.Basic, sp.Basic] = {}
    for p, c in positive:
        found = [
            (sp.S.Zero if fractions else abs(c / m), place, factor)
            for place, (_, _, _, m) in enumerate(hosts)
            if p.free_symbols and (factor := taken(p, c / m)) is not None
        ]
        if found:
            _, place, factor = min(found, key=lambda e: e[:2])
            assigned[place].append((p, c, factor))
        else:
            leftover[p] = c
    written = [host_term(place, assigned[place], sp.S.One) for place in range(len(hosts))]
    for _, place in sorted(
        (sp.S.Zero if fractions else abs(weight / m), place)
        for place, (_, _, _, m) in enumerate(hosts)
    ):
        value = numeric(weight / hosts[place][3])
        term = None if value is None else host_term(place, assigned[place], value)
        if term is not None:
            written[place] = term
            weight = sp.S.Zero
            break
    terms += written

    def kind(p: sp.Basic) -> str:
        """Which bases share a logarithm: those with a variable, and numbers without a
        root; a number with one only goes into a number multiplied out, above."""
        if p.free_symbols:
            return "variable"
        return "root" if _has_root(p) else "number"

    def group(host: sp.Basic, sign: int, number: bool) -> tuple | None:
        """The logarithm about `host` with a coefficient of sign `sign`: its
        coefficient, the bases it takes and its argument, with the logarithm of
        rationals if `number`; or None where it can't."""
        k = sign * abs(leftover[host])
        members, factors = [], []
        for p, c in leftover.items():
            factor = taken(p, c / k)
            if factor is not None and (p == host or kind(p) == kind(host) != "root"):
                members.append(p)
                factors.append(factor)
        value = numeric(weight / k) if number else sp.S.One
        if host not in members or value is None:
            return None
        joined = argument(factors, value)
        if joined is None:
            return None
        return k, members, joined

    # The logarithms of positive numbers are one, over the largest coefficient they
    # are whole multiples of, with the number multiplied out, where that is shorter:
    # `LN(4*SQRT(3) + 7)/2` for `LN(2*SQRT(3) + 3) - LN(3)/2`.
    numbers = {p: c for p, c in leftover.items() if not p.free_symbols}
    if numbers and len(numbers) + (weight != 0) > 1:
        shares = [*numbers.values(), *([weight] if weight != 0 else [])]
        k = _rational_content(shares)
        k = -k if all(c < 0 for c in shares) else k
        separate = sp.Add(*(c * sp.log(p) for p, c in numbers.items()), weight * sp.log(base))
        if all(_small_rational(c / k) for c in shares) and _small_power(base, weight / k):
            joined = sp.expand(
                sp.Mul(*(p ** (c / k) for p, c in numbers.items()), base ** (weight / k))
            )
            # The number is a base of its own, written as the split takes it: not
            # `18*SQRT(5) - 36`, whose content it would take out.
            alone = sum_.fresh()
            alone.split(finish(joined), k)
            alone.conjugates_paired()
            bases = [(p, c) for p, c in alone.positive.items() if c != 0]
            if len(bases) == 1 and alone.entries() == 1 and not alone.others:
                (joined, k), = bases
                if sp.count_ops(k * sp.log(joined)) < sp.count_ops(separate):
                    terms.append(k * sp.log(joined))
                    for p in numbers:
                        del leftover[p]
                    weight = sp.S.Zero
    while leftover:
        host = min(
            leftover,
            key=lambda p: (abs(leftover[p]), bool(leftover[p] < 0), sp.default_sort_key(p)),
        )
        # The one that takes the most bases, written positive unless all are
        # negative, then with the logarithm of rationals.
        found = []
        for sign in (1, -1):
            for number in (True, False) if weight != 0 else (False,):
                joined = group(host, sign, number)
                if joined is not None:
                    members = joined[1]
                    negative = all(leftover[p] < 0 for p in members) and (
                        not number or weight < 0
                    )
                    rank = (-len(members), (sign > 0) == negative, not number)
                    found.append((rank, number, joined))
        if not found:
            terms.append(leftover[host] * logarithm(host))
            del leftover[host]
            continue
        _, number, (k, members, joined) = min(found, key=lambda e: e[0])
        for p in members:
            del leftover[p]
        if number:
            weight = sp.S.Zero
        terms.append(k * logarithm(joined))
    if weight != 0 and fractions:
        q = sp.Rational(weight).q
        terms.append(sp.log(base ** (weight * q)) / q)
    elif weight != 0:
        terms.append(weight * sp.log(base))
    return terms


def _ranked(argument: sp.Basic) -> tuple[int, tuple]:
    """How an argument of unknown sign ranks to take positive bases: highest degree
    first, then by sympy's order."""
    return -_degree(argument), sp.default_sort_key(argument)


def _extracted_power(expression: sp.Basic, whatever: bool = False) -> sp.Basic | None:
    """`k*LN(z)`, if `expression` is a logarithm of `z^k` that may be split.

    Section 6.2 gives `k*LN(x) <-> LN(x^k)` for rational `k` when `x` is nonnegative,
    and for any `x` when `-1 < k <= 1`. An even power of a real `x` equals that power of
    its absolute value, so it is split too: `LN(x^2)` is `2*LN(ABS(x))` and `LN(x^(-2))`
    is `-2*LN(ABS(x))`, following the original.

    A product or a polynomial that is a power as a whole counts as one: `LN(4*x^2)` is
    `2*LN(2*ABS(x))` and `LN(x^2 + 2*x + 1)` is `2*LN(ABS(x + 1))`.

    A factor `#e^u` with real `u` is positive, so its logarithm leaves whatever it
    multiplies: `LN(2*x^3*#e^x)` is `LN(2*x^3) + x`.

    `whatever` splits a power of any base and exponent, as Branch Any does.
    """
    if not isinstance(expression, sp.log) or len(expression.args) != 1:
        return None
    argument = expression.args[0]
    if argument.is_Rational and argument.is_positive:
        power = sp.perfect_power(argument)
        return power[1] * sp.log(power[0]) if power else None
    root = _root_of_rational(argument)
    if root is not None:
        # A root of a rational: `LN(SQRT(210)/15)` is `LN(14/15)/2`.
        value, q = root
        base, exponent = sp.perfect_power(value) or (value, 1)
        return sp.Rational(exponent, q) * sp.log(base)
    if argument.is_Mul:
        exponentials, rest = sp.sift(
            argument.args,
            lambda factor: isinstance(factor, sp.exp) and factor.args[0].is_real is True,
            binary=True,
        )
        if exponentials:
            remaining = sp.log(sp.Mul(*rest))
            split = _extracted_power(remaining, whatever)
            exponents = sp.Add(*(factor.args[0] for factor in exponentials))
            return (remaining if split is None else split) + exponents
    if argument.is_Add and argument.is_polynomial():
        argument = sp.factor(argument)
    if argument.is_Mul:
        power = _whole_power(argument)
        if power is None:
            return None
        base, exponent = power
    elif argument.is_Pow:
        base, exponent = argument.args
    else:
        return None
    if base.is_positive and exponent.is_extended_real and not exponent.is_Rational:
        # A real power of a positive base: `LN(2^(2 - x))` is `(2 - x)*LN(2)`.
        return exponent * sp.log(base)
    if not exponent.is_Rational:
        return None
    if whatever or base.is_nonnegative or bool(-1 < exponent <= 1):
        return exponent * sp.log(base)
    if exponent.is_Integer and exponent.is_even and real_where_defined(base):
        return exponent * sp.log(_magnitude(base))
    return None


def _magnitude(expression: sp.Basic) -> sp.Basic:
    """`ABS(expression)`, with the factors known nonnegative outside the bars as they are
    written, where sympy would write `(SQRT(q^2 + 1) - q)^2` as `(q - SQRT(q^2 + 1))^2`,
    and the reciprocal outside: `x/ABS(y)`, where sympy answers `x*ABS(1/y)` for a
    positive `x`."""
    kept, barred = sp.sift(
        sp.Mul.make_args(expression),
        lambda factor: bool(factor.is_nonnegative),
        binary=True,
    )
    bars = sp.Abs(sp.Mul(*barred)).replace(
        lambda e: isinstance(e, sp.Abs) and e.args[0].is_Pow and e.args[0].exp.is_Integer,
        lambda e: sp.Abs(e.args[0].base) ** e.args[0].exp,
    )
    return sp.Mul(*kept) * bars


def _whole_power(product: sp.Mul) -> tuple[sp.Basic, sp.Integer] | None:
    """`(z, k)` where `product` is `z^k`, for the largest integer `k` above one.

    Every factor must be an integer power and a numeric coefficient a perfect power:
    `4*x^2` is `(2*x)^2` and `x^4*y^2` is `(x^2*y)^2`, while `2*x^2` and `x^2*y` aren't
    powers. `k` is negative if every exponent is: `1/(x^2*y^2)` is `(x*y)^(-2)`.
    """
    coefficient, rest = product.as_coeff_Mul()
    powers = [factor.as_base_exp() for factor in sp.Mul.make_args(rest)]
    if not all(exponent.is_Integer for _, exponent in powers):
        return None
    exponents = [exponent for _, exponent in powers]
    root = sp.S.One
    if coefficient != 1:
        if not (coefficient.is_Rational and coefficient.is_positive):
            return None
        perfect = sp.perfect_power(coefficient)
        if not perfect:
            return None
        root, exponent = perfect
        exponents.append(exponent)
    k = sp.Integer(sp.igcd(*exponents))
    if k < 2:
        return None
    if all(exponent < 0 for _, exponent in powers):
        k = -k
    if coefficient != 1:
        root = root ** (exponents[-1] / abs(k))
        if k < 0:
            root = 1 / root
    return root * sp.Mul(*(base ** (exponent / k) for base, exponent in powers)), k


def _root_of_rational(argument: sp.Basic) -> tuple[sp.Rational, int] | None:
    """`(r, q)` where `argument` is the `q`th root of the positive rational `r`, for the
    least `q` above one, or None: a product of rational powers of positive rationals,
    such as `6^(1/4)*7^(3/4)/7`, the fourth root of 6/7."""
    if not argument.is_number or argument.is_Rational:
        return None
    factors = sp.Mul.make_args(argument)
    if not all(
        (factor.is_Rational and factor.is_positive)
        or (factor.is_Pow and factor.exp.is_Rational and factor.base.is_Rational
            and factor.base.is_positive)
        for factor in factors
    ):
        return None
    q = lcm(*(factor.exp.q for factor in factors if factor.is_Pow))
    if q > _LOG_POWER or not all(
        _small_power(base, exponent * q)
        for base, exponent in (factor.as_base_exp() for factor in factors)
    ):
        return None
    return sp.Mul(*(factor**q for factor in factors)), q


# SymPy issue, still in 1.15.0rc3: `logcombine(12345678901/98765432109*log(13/20))`
# exhausts memory, as `Integer._eval_power` takes the root of a rational for a long
# exponent denominator.
def _small_rational(number: sp.Basic) -> bool:
    return bool(number.is_Rational) and max(abs(number.p), number.q) <= _LOG_POWER


def _small_power(argument: sp.Basic, power: sp.Rational) -> bool:
    """Whether `argument^power` is a number of at most `_LOG_BITS` bits, when the
    argument is a rational."""
    if not argument.is_Rational:
        return True
    bits = max(abs(argument.p), argument.q).bit_length()
    return bits * abs(power.p) <= _LOG_BITS


#: The largest numerator or denominator of a rational the logarithm's power rule takes.
_LOG_POWER = 1000

#: The largest power of a number, in bits, the logarithm's power rule builds.
_LOG_BITS = 4096
