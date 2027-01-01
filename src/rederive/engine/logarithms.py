"""Represent logarithms by additive coordinates in scalar arithmetic.

`_Logarithms.split` proves which factors can contribute separate coordinates.
`LogView` gives the coordinates local names for one arithmetic operation.
`_rejoined` writes its resulting coefficients under the selected direction.

`_small_rational` and `_small_power` bound the powers the join builds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from math import gcd
from typing import NamedTuple

import sympy as sp

from rederive.engine import complex_forms, positivity
from rederive.engine.complex_forms import plain_parts
from rederive.engine.conjugates import conjugates, minuses
from rederive.engine.context import Branch, Context, Direction, Precision
from rederive.engine.coordinates import Calls, Coordinate, factorization
from rederive.engine.generators import common_factors, is_kernel, rational_content, rational_gcd
from rederive.engine.reach import expands_within_reach
from rederive.engine.signs import real_where_defined

__all__ = ["LogView"]


#: Construct a new logarithm argument in its own arithmetic region.
Finish = Callable[[sp.Basic], sp.Basic]


#: Only these primes may be multiplied together on output. The complementary
#: factor is an independent atom. Reconstructing it by factoring the product
#: of several such atoms would require an unbounded factorization.
_PRIMES = tuple(sp.primerange(2, 1024))


def _integer(n: int) -> Iterator[tuple[sp.Integer, int]]:
    for p in _PRIMES:
        if p * p > n:
            break
        if n % p == 0:
            power = sp.multiplicity(p, n)
            n //= p**power
            yield sp.Integer(p), power
    if n > 1:
        yield sp.Integer(n), 1


class _Valuations(NamedTuple):
    """The rational part of a row, with zero weights removed.

    On the smooth part rational gcd gives the unique positive common
    coefficient and relatively prime integer exponents. The resulting
    fraction is in lowest terms, so trial division recovers exactly these
    exponents. A residual has no such guarantee and keeps its own log.

    A fraction that cannot be rebuilt within the bounds stays whole.
    Even when each side has just one residual, several such fractions
    in a row could lose their pairing. Splitting LN((n+1)/n) into two
    large logarithms can destroy every significant digit on evaluation.
    """

    atoms: tuple[tuple[sp.Rational, sp.Basic], ...]

    @classmethod
    def of(cls, numbers: dict[sp.Rational, sp.Basic]) -> _Valuations:
        atoms = {}
        for value, amount in numbers.items():
            # A ratio and its reciprocal must share a column even when
            # opaque. The coefficient remembers its orientation.
            if value < 1:
                value, amount = 1 / value, -amount
            fraction = value.q != 1
            if fraction and max(value.p, value.q).bit_length() > _RATIO_BITS:
                _add(atoms, value, amount)
                continue
            factors = [
                (p, sign * n) for v, sign in ((value.p, 1), (value.q, -1))
                for p, n in _integer(v)
            ]
            if fraction and any(p > _PRIMES[-1] for p, _ in factors):
                _add(atoms, value, amount)
                continue
            for atom, power in factors:
                _add(atoms, atom, amount * power)
        return cls(tuple(sorted((p, k) for p, k in atoms.items() if k != 0)))

    def product(self) -> tuple[sp.Rational, sp.Rational, sp.Basic]:
        """One bounded smooth power and the other independent terms."""
        def separate(atoms):
            return sp.Add(*(
                -k * sp.log(1 / p) if k.is_negative else k * sp.log(p)
                for p, k in atoms
            ))

        smooth, opaque = sp.sift(
            self.atoms, lambda t: bool(t[0].is_Integer and t[0] <= _PRIMES[-1]), binary=True,
        )
        if smooth and all(k.is_Rational for _, k in smooth):
            scale = rational_gcd([k for _, k in smooth])
            powers = [(p, k / scale) for p, k in smooth]
            if (
                all(_small_rational(n) for _, n in powers)
                and sum(p.p.bit_length() * abs(n.p) for p, n in powers) <= _LOG_BITS
            ):
                product = sp.Mul(*(p**n for p, n in powers))
                if _small_power(product, sp.S.One):
                    return scale, product, separate(opaque)
        return sp.S.Zero, sp.S.One, separate(self.atoms)


class LogView:
    """Write an arithmetic region in coordinates linear in its logarithms.

    Each positive factor contributes an additive coordinate. The unsplit
    remainder contributes one principal logarithm. In particular two unknown
    phases never share a coordinate. A rational contributes the exponents
    of its small prime factors, so LN(6) and LN(2) + LN(3) go into arithmetic
    as the very same sum.

    The arithmetic writer collects and cancels in these coordinates.
    They stay named through a change of basis, so only the final rows
    are joined. In (x+1)*LN(2) + x*LN(3) the coefficient of x is LN(6),
    while in (x+1)*LN(6) the factored product stays factored.

    The region owns the calculation between `lower` and `write`.
    `finish` constructs a new argument introduced by a split or join.
    """

    def __init__(self, context: Context, calls: Calls, finish: Finish) -> None:
        self.finish = finish
        self.approximate = context.precision is Precision.APPROXIMATE
        self.direction = context.logarithm
        self.branch = context.branch
        self.calls = calls
        self.names: dict[sp.Basic, sp.Dummy] = {}
        self.columns: dict[sp.Dummy, _Column] = {}

    def lower(self, expression: sp.Basic, prepare: Finish | None = None) -> sp.Basic:
        """Use the same boundary as the builder, including denominators.
        L*L and L² have the same coordinates. Only linear rows are joined."""
        replacements = {}
        pending = [expression]
        while pending:
            node = pending.pop()
            if node in replacements or not node.has(sp.log):
                continue
            if isinstance(node, sp.log) and len(node.args) == 1:
                argument = node.args[0] if prepare is None else prepare(node.args[0])
                if (
                    argument.has(sp.Float, sp.zoo, sp.nan, sp.oo, -sp.oo)
                    or argument.is_zero
                    or self.approximate and argument.is_number
                ):
                    replacements[node] = sp.log(argument)
                    continue
                parts = _Logarithms(self.branch, self.direction)
                parts.split(argument, self.finish)
                # Removing a positive factor or a fractional power can
                # expose a complex base. Split before collecting columns
                # so its log modulus participates in the same arithmetic.
                for base in tuple(parts.unknown):
                    if base != argument and base.has(sp.I):
                        log = sp.log(base)
                        if not isinstance(log, sp.log):
                            continue
                        split = complex_forms.head(log)
                        if split != log:
                            weight = parts.unknown.pop(base)
                            parts.others.append(weight * self.lower(self.finish(split)))
                free = sp.Add(*parts.others)
                coordinates = self._coordinates(parts)
                # A real exponent lowered to a coefficient can itself
                # contain logarithms. Only these strictly inner logs are
                # still visible. The columns are already opaque symbols.
                if coordinates.has(sp.log):
                    coordinates = self.lower(coordinates)
                replacements[node] = free + coordinates
            elif not is_kernel(node, rational=True):
                pending.extend(node.args)
            elif prepare is not None and isinstance(node, (sp.Pow, sp.exp, sp.Abs, sp.sign)):
                # Finish the arithmetic immediately inside this head.
                # A nested call owns its own operands and is already built.
                replacements[node] = node.func(*(
                    prepare(arg)
                    if isinstance(arg, sp.log) or not is_kernel(arg, rational=True) and arg.has(sp.log)
                    else arg
                    for arg in node.args
                ))
            else:
                # The same log may also occur outside this opaque call.
                # Stop xreplace from touching its operands in that case.
                replacements[node] = node
        return expression.xreplace(replacements)

    def _name(self, base: sp.Basic, *, positive: bool = True) -> sp.Dummy:
        key = self.calls.argument(base)
        if key not in self.names:
            name = Coordinate(sp.log(base, evaluate=False))
            self.names[key] = name
            self.columns[name] = _Column(base, positive)
        return self.names[key]

    def _coordinates(self, parts: _Logarithms) -> sp.Basic:
        return sp.Add(
            *(k * self._name(u, positive=False) for u, k in parts.unknown.items()),
            *(k * self._name(p) for p, k in parts.positive.items()),
            *(k * self._name(p) for p, k in _Valuations.of(parts.numbers).atoms),
        )

    def write(self, value: sp.Basic) -> sp.Basic:
        """Read the rows of the collected polynomial, preserving its factors.

        A generator can occur inside a log, so x*y*Lx and x*(y*Ly + y*L2)
        can stand at different levels. The three cells have the same row
        key x*y. Remember where they came from so the free part of each
        coefficient and unrelated factored products stay in place.
        """
        if self.columns.keys().isdisjoint(value.free_symbols):
            return value
        rows: dict[sp.Basic, list[_Cell]] = {}
        products = []

        def read(
            coefficient: sp.Basic,
            key: sp.Basic,
            scale: sp.Rational,
            depth: int,
        ) -> list[sp.Basic]:
            terms = []
            for term in sp.Add.make_args(coefficient):
                if self.columns.keys().isdisjoint(term.free_symbols):
                    terms.append(term)
                    continue
                # Take the weight first. Constructing (u + v)/n here
                # would distribute the denominator.
                k, factor, entry = Coordinate.column(term, *self.columns)
                if k == 0:
                    continue
                monomial = key * factor
                if entry in self.columns:
                    # Choose an orientation for comparing rows only. The
                    # scale converts both ways, so writing a row preserves
                    # the actual factor, e.g. (1-n) in (1-n)*LN(x).
                    orientation = scale
                    if monomial.is_Add and monomial.could_extract_minus_sign():
                        monomial, orientation = -monomial, -scale
                    cell = _Cell(terms, depth, factor, orientation, k, self.columns[entry])
                    rows.setdefault(monomial, []).append(cell)
                elif entry.is_Add:
                    child = read(entry, monomial, scale * k, depth + 1)
                    products.append((terms, factor, k, child))
                else:
                    # A nonlinear monomial has no additive join across
                    # factors. Read each remaining factor independently.
                    terms.append(term.func(*map(self.write, term.args)))
            return terms

        result = read(value, sp.S.One, sp.S.One, 0)
        for cells in rows.values():
            self._emit(cells)
        # Children precede their parents. Rebuilding the stored factors
        # closes each coefficient once, including its non-logarithmic part.
        for terms, factor, k, child in products:
            terms.append(sp.Mul(factor, k, sp.Add(*child)))
        return sp.Add(*result)

    def _emit(self, cells: list[_Cell]) -> None:
        """Join a complete row where its outermost contribution stood."""
        row = _Logarithms(self.branch, self.direction)
        for cell in cells:
            base, positive = cell.column
            amount = cell.scale * cell.weight
            if not positive:
                _add(row.unknown, base, amount)
            elif base.is_Rational:
                _add(row.numbers, base, amount)
            else:
                _add(row.positive, base, amount)

        paired = len(row.unknown) > 1 and row.pair_conjugates(self.finish)
        if len(cells) > 1 and not (paired or row.positive or row.numbers):
            # Independent unknown phases stay in their original products.
            for cell in cells:
                self._emit([cell])
            return

        # Emit one coefficient for the entire row. Separate products
        # would expose a common factor only on a second collection.
        place = min(cells, key=lambda cell: cell.depth)
        closed = row.closed(self.finish)
        joined = sp.Add(*_rejoined(closed, self.direction, self.branch, self.finish))
        place.terms.append(sp.Mul(place.factor, 1 / place.scale, joined))


class _Column(NamedTuple):
    base: sp.Basic
    positive: bool


class _Cell(NamedTuple):
    """One logarithmic column in a factored coefficient.

    The scale is the product of rational weights outside the coefficient.
    The local term itself is weight * factor * column.
    """

    terms: list[sp.Basic]
    depth: int
    factor: sp.Basic
    scale: sp.Rational
    weight: sp.Rational
    column: _Column


#: The largest sum in a logarithm's argument, by operation count, that the split
#: factors or puts over one denominator (see `_Logarithms._sum_taken`).
_LOG_FACTORED = 60


#: What the logarithm rules make of a sum: the logarithms of arguments of unknown sign,
#: and those of positive bases, each with its coefficient, those of positive rationals,
#: and the terms the split took out of the logarithms.
class _Logarithms:
    """The logarithms of a sum taken apart (see `LogView`): `unknown` maps an
    argument of unknown sign to its coefficient, `positive` a positive base to its
    coefficient, `numbers` a positive rational to its coefficient, and `others` holds
    the terms taken out of an argument, as `u` of `#e^u`."""

    def __init__(self, branch: Branch, direction: Direction) -> None:
        self.unknown: dict[sp.Basic, sp.Basic] = {}
        self.positive: dict[sp.Basic, sp.Basic] = {}
        self.numbers: dict[sp.Basic, sp.Basic] = {}
        self.others: list[sp.Basic] = []
        self.branch = branch
        self.direction = direction

    def split(
        self, argument: sp.Basic, finish: Finish, coefficient: sp.Basic = sp.S.One,
    ) -> None:
        """Take `LN(argument)` apart: every factor proved positive comes
        out, as a positive base or a rational, and what is left is one argument of
        unknown sign. For a positive `p`, `LN(p^e*u)` is `e*LN(p) + LN(u)` whatever `u`
        is, since multiplying by a positive number keeps the argument of `u`."""
        rest = self._taken(argument, coefficient)
        if rest == 1:
            return
        # A complex constant such as 2 + i can still meet its conjugate.
        if rest.is_number and not (rest.is_Add and rest.has(sp.I)):
            self.others.append(coefficient * sp.log(rest))
            return
        if positivity.positive(rest):
            self._positive(rest, coefficient)
            return
        # One entry for the forms the directions write: a power comes out as Auto and
        # Expand take it out (see `_extracted_power`), `LN(SQRT(x))` being `LN(x)/2`,
        # and an argument with bars is the square they come from, so that `LN(x^6)` and
        # `6*LN(ABS(x))` are `3*LN(x^2)`, and `LN(2*x^2)` stays one logarithm.
        base = rest
        extracted = _extracted_power(rest, self.branch)
        if extracted is not None and _small_rational(extracted[1]):
            base, amount = extracted
            coefficient *= amount
        bars = base.atoms(sp.Abs)
        # Keep a sum under the bars factored.
        # Under Any a square would lose the bars on extraction.
        if (
            bars and base.is_nonnegative and self.branch is not Branch.ANY
            and not any(bar.has(sp.Add) for bar in bars)
        ):
            base, coefficient = base**2, coefficient / 2
        # A new base has its own arithmetic. The same coefficient row
        # must receive any positive factors exposed there. In particular
        # 1 - COS(2*t) can supply a 2 in Auto, and SIN(t)^2 a 1/2 in Collect.
        if base != rest:
            base = self._taken(finish(base), coefficient)
        if base != 1:
            _add(self.unknown, base, coefficient)

    def _positive(self, base: sp.Basic, coefficient: sp.Basic) -> None:
        if base.is_Rational:
            _add(self.numbers, base, coefficient)
            return
        base = self.primitive(base, coefficient)
        # Coordinate a conjugate by its norm before multiplication or
        # division: LN(a-b) = LN(a²-b²) - LN(a+b). A positive norm
        # proves the partner positive wherever the given log exists.
        # Only descend into root-free norms. This needs no search among
        # siblings, and the same base has one coordinate in every row.
        negative_terms = minuses(base)
        if negative_terms:
            for partner, norm in conjugates(base):
                if (
                    minuses(partner) < negative_terms
                    and not _has_root(norm) and positivity.positive(norm)
                ):
                    rest = self._taken(norm, coefficient)
                    if rest != 1:
                        _add(self.positive, rest, coefficient)
                    base, coefficient = partner, -coefficient
                    break
        _add(self.positive, base, coefficient)

    def primitive(self, base: sp.Basic, coefficient: sp.Basic) -> sp.Basic:
        """Credit the rational content of a sum to the row at its actual weight."""
        if base.is_Add:
            content, base = rational_content(base)
            if content != 1:
                _add(self.numbers, content, coefficient)
        return base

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
        if part.is_Pow and part.exp.is_Rational:
            # `(p*u)^e` is `p^e*u^e` for a positive `p`, whatever `e` and `u` are.
            base, exponent = part.args
            return self._taken(base, scale * exponent) ** exponent
        if part.is_Pow and part.exp.is_extended_real and positivity.positive(part.base):
            # A real exponent is part of the coefficient *before* arithmetic.
            # Strict positivity matters. At x = z = 0, LN(x^z) is zero
            # whereas z*LN(x) is indeterminate.
            weight = scale * part.exp
            base = self._taken(part.base, weight)
            if base != 1:
                self._positive(base, weight)
            return sp.S.One
        if isinstance(part, sp.exp) and part.args[0].is_extended_real:
            # `#e^u` is positive, and `LN(#e^u)` is `u`, for a real `u`.
            self.others.append(scale * part.args[0])
            return sp.S.One
        if part.is_Add:
            return self._sum_taken(part, scale)
        # A magnitude shares the coordinate of its square (see split).
        if not isinstance(part, sp.Abs) and _positive_factor(part):
            self._positive(part, scale)
            return sp.S.One
        return part

    def _sum_taken(self, total: sp.Add, scale: sp.Basic) -> sp.Basic:
        """Index positive polynomial factors before combining logarithms.

        A positive polynomial and the same polynomial inside a larger
        product must contribute the same columns, even when every power
        is one. Multiplicities belong to the row. They can change by
        addition or cancellation. Keep an unproved phase together.
        """
        if total.is_negative:
            return -self._taken(-total, scale)
        primitive = self.primitive(total, scale)
        factors = (
            factorization(primitive)
            if sp.count_ops(primitive) <= _LOG_FACTORED else None
        )
        if factors is None:
            common, rest = common_factors(primitive, lambda _: True)
            number, found = sp.S.One, [(f, 1) for f in (*common, rest)]
        else:
            number, found = factors
        written = number * sp.Mul(*(f**n for f, n in found))
        if not written.is_Add and any(n < 0 for _, n in found):
            return self._taken(written, scale)
        if written.is_Add:
            if _positive_factor(primitive):
                self._positive(primitive, scale)
                return sp.S.One
            return primitive
        # Keep a factorization only if it exposes a positive factor or
        # makes the whole polynomial a power. A product of unrelated
        # unknown phases is still one argument.
        if any(_positive_factor(f) for f, _ in found) or gcd(*(n for _, n in found)) > 1:
            return self._taken(written, scale)
        return primitive

    def pair_conjugates(self, finish: Finish) -> bool:
        """Combine conjugate arguments of equal weight and report whether any paired.

        At a negative real point both principal phases are pi. Require a nonzero
        imaginary part or a nonnegative real part to exclude it.
        """
        # Compare coordinates. Rebuilding the partner can distribute a coefficient,
        # e.g. 2*i*(y²+1) becomes i*(2*y²+2).
        pending = {}
        paired = False
        for base, amount in tuple(self.unknown.items()):
            if not base.has(sp.I):
                continue
            parts = plain_parts(_laurent(base))
            if parts is None:
                continue
            real, imaginary = parts
            partner = pending.pop((real, -imaginary, amount), None)
            if partner is None:
                pending[real, imaginary, amount] = base
                continue
            if not (positivity.nonzero(imaginary) or positivity.nonnegative(real)):
                continue
            square = real**2 + imaginary**2
            if not expands_within_reach(square):
                continue
            del self.unknown[base], self.unknown[partner]
            self.split(finish(square), finish, amount)
            paired = True
        return paired

    def closed(self, finish: Finish) -> _Row:
        """Complete the constant part before any symbolic host receives it."""
        # Unpaired complex constants keep their own logarithm. They cannot absorb
        # another factor or acquire a radical from a fractional coefficient.
        for base in tuple(self.unknown):
            if base.is_number:
                self.others.append(self.unknown.pop(base) * sp.log(base))
        constants = {
            b: k for b, k in self.positive.items() if k and not b.free_symbols and _has_root(b)
        }
        factors = [(a, k) for a, k in self.positive.items() if k and a not in constants]
        if constants:
            weight, base, remaining = _Valuations.of(self.numbers).product()
            if remaining == 0:
                compact = _compact_number(constants, weight, base, finish, self.direction)
                if compact is not None:
                    argument, amount = compact
                    self.numbers.clear()
                    constants.clear()
                    if argument.is_Add:
                        # An irreducible primitive sum or its unit conjugate.
                        partner = _partner(argument)
                        if partner is not None and minuses(partner) < minuses(argument):
                            argument, amount = partner, -amount
                        constants[argument] = amount
                    else:
                        # Only rational powers of rationals are admitted here.
                        self._taken(argument, amount)
        return _Row(
            tuple((a, k) for a, k in self.unknown.items() if k),
            tuple(sorted(factors, key=lambda pair: sp.default_sort_key(pair[0]))),
            _Valuations.of(self.numbers),
            sp.Add(*self.others, *(k * sp.log(a) for a, k in constants.items())),
        )


class _Row(NamedTuple):
    """One coefficient after collecting all linear contributions.

    Unknown complex phases stay independent. Positive symbolic factors
    can be distributed among them. Closed constants have already supplied
    their rational content and share no generators with the symbols.
    """

    phases: tuple[tuple[sp.Basic, sp.Rational], ...]
    factors: tuple[tuple[sp.Basic, sp.Rational], ...]
    rational: _Valuations
    constant: sp.Basic


def _positive_factor(part: sp.Basic) -> bool:
    # A factor proved nonnegative can only be positive wherever
    # the logarithm exists. This is local to the argument. It says
    # nothing about the same variable elsewhere in a sum or call.
    return positivity.nonnegative(part) and not part.is_zero


def _add(entries: dict[sp.Basic, sp.Basic], key: sp.Basic, amount: sp.Basic) -> None:
    entries[key] = entries.get(key, sp.S.Zero) + amount


def _partner(base: sp.Basic) -> sp.Basic | None:
    """The conjugate of the positive `base` that multiplies with it to 1, or None."""
    found = (conjugate for conjugate, norm in conjugates(base) if norm == 1)
    return next(found, None)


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


def _compact_number(
    numbers: dict[sp.Basic, sp.Basic],
    weight: sp.Basic, base: sp.Basic, finish: Finish, direction: Direction,
) -> tuple[sp.Basic, sp.Rational] | None:
    """Try writing the remaining closed constants as one logarithm.

    After collection, prefer a shorter display such as LN(4*SQRT(3) + 7)/2
    for LN(2*SQRT(3) + 3) - LN(3)/2. Even small exponents can make a
    product of sums too large to expand.
    """
    if not numbers or len(numbers) + (weight != 0) <= 1:
        return None
    shares = [*numbers.values(), *([weight] if weight != 0 else [])]
    k = rational_gcd(shares)
    if all(c < 0 for c in shares):
        k = -k
    if not all(_small_rational(c / k) for c in shares) or not _small_power(base, weight / k):
        return None
    powers = [(p, c / k) for p, c in numbers.items()]
    if weight:
        powers.append((base, weight / k))
    product = sp.Mul(*(p**n for p, n in powers))
    if not expands_within_reach(product):
        return None
    # Compare one primitive row. Including its common coefficient
    # would charge a separate multiplication to every unjoined log.
    value = finish(sp.expand(product))
    # A primitive sum re-enters as one closed coordinate. A rational
    # monomial contributes only valuations. Anything else could expose a
    # different combination of columns after printing.
    if value.is_Add:
        # Expand still reduces exact dependence among roots (including
        # cancellation to one), but does not introduce a new sum.
        if direction is Direction.EXPAND:
            return None
        if rational_content(value)[0] != 1 or not positivity.positive(value):
            return None
    elif not all(
        b.is_Rational and b.is_positive and n.is_Rational
        for b, n in value.as_powers_dict().items()
    ):
        return None
    separate = sp.Add(*(n * sp.log(p) for p, n in powers))
    return (value, k) if sp.count_ops(sp.log(value)) < sp.count_ops(separate) else None


def _laurent(argument: sp.Basic) -> sp.Basic:
    """Read a monomial denominator as negative powers of the generators.

    The split needed one quotient to identify equal arguments. At readout
    (a*x + b)/a can be x + b/a. Ordinary arithmetic still gathers terms
    that share their denominator, and a sum in the denominator stays whole.
    """
    top, bottom = sp.fraction(argument)
    if (
        bottom.free_symbols
        and all(is_kernel(b, rational=True) and n.is_Integer
                for b, n in bottom.as_powers_dict().items())
        and expands_within_reach(top)
    ):
        return sp.expand_mul(argument, deep=False)
    return argument


def _rejoined(
    row: _Row, direction: Direction, branch: Branch, finish: Finish,
) -> list[sp.Basic]:
    """The terms of a sum of logarithms taken apart, joined again as `direction` says,
    each argument written finished by `finish`.

    Each logarithm of an argument of unknown sign takes back the positive bases whose
    coefficient is a multiple of its own that the direction takes, a whole one under
    Auto: `LN(x) + LN(q^2 + 1)` is `LN(x*(q^2 + 1))`, `LN(x) + 3*LN(q^2 + 1)/2` stays,
    and `LN(x)/2 + LN(q^2 + 1)` is `LN(x*(q^2 + 1)^2)/2`. A fraction left outside would
    put a root in the argument, which the split takes out again. Collect can write
    `k*LN(u)` as `LN(u^k)` for principal powers with `k` in (-1, 1) and takes any
    power of a positive base. It gives `LN(SQRT(x)*(y^2 + 1))` for `LN(x)/2 + LN(y^2 + 1)`
    but keeps the half outside `LN(x + #i)/2` to avoid nested radicals.

    A base goes to the argument that takes it to the lowest power, then to the one of
    highest degree, which is written first (under Collect, one of coefficient 1 first):
    `LN(x + 1) + LN(x^3 + 1) + LN(x^2 + 1)` is `LN((x^2 + 1)*(x^3 + 1)) + LN(x + 1)`.
    The bases no argument takes are joined among themselves, below.

    In an argument, a conjugate to a negative power is written as its partner's
    positive power where the two multiply to 1: `LN(x/(SQRT(q^2 + 1) - q))` is
    `LN(x*(SQRT(q^2 + 1) + q))`. The numerical radicals in `row.constant`
    already stand in their final form.

    The smooth rational product goes into the first argument that takes it to a whole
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

    def written(argument: sp.Basic) -> sp.Basic:
        return finish(_laurent(argument))

    def logarithm(argument: sp.Basic) -> sp.Basic:
        """The logarithm of a finished argument, with a power out of it where the
        direction takes powers out, and the base the power leaves finished in turn."""
        if direction is not Direction.COLLECT:
            extracted = _extracted_power(argument, branch)
            if extracted is not None:
                base, power = extracted
                return power * sp.log(finish(base))
        return sp.log(argument)

    terms = [row.constant]
    if direction is Direction.EXPAND:
        weight, base, separate = row.rational.product()
        terms.extend(k * logarithm(written(u)) for u, k in row.phases + row.factors)
        return [*terms, weight * sp.log(base), separate]
    fractions = direction is Direction.COLLECT

    # Each argument of unknown sign `u`, with its coefficient `k`, and the base and
    # multiplicity it is written with: `k*LN(u)` is `LN(u^k)` under Collect.
    hosts = []
    for u, k in row.phases:
        # A negative base can introduce a complex scalar, and a complex square
        # root can expand into nested radicals. An odd-denominator real root
        # need not have the phase of a fractional principal logarithm.
        if (
            fractions and _small_rational(k) and -1 < k < 1
            and not (k.q == 2 and u.has(sp.I))
            and not u.is_nonpositive and not (branch is Branch.REAL and k.q % 2)
        ):
            hosts.append((u**k, sp.S.One))
        else:
            hosts.append((u, k))
    hosts.sort(key=lambda e: (fractions and e[1] != 1, *_ranked(e[0])))

    def admitted(power: sp.Basic) -> bool:
        return _small_rational(power) and (power.is_Integer or fractions)

    def factor(p: sp.Basic, power: sp.Basic) -> sp.Basic:
        if power < 0 and (partner := _partner(p)) is not None:
            return partner**-power
        return p**power

    def argument(
        product: sp.Basic, value: sp.Basic, weight: sp.Basic,
    ) -> sp.Basic | None:
        """The product scaled by the rational `value`, or None where that is a
        sum of unknown sign which a fraction, multiplied into it, leaves with no term of
        coefficient 1: `LN(x + 1) - LN(2)` stays, while `x^2 + x/2 + 1` and the
        positive `#e^x/2 + #e^(-x)/2` are written so."""
        joined = product * value
        # A positive scale can be inside or outside a magnitude. Decide
        # on it from the same sum in LN(ABS(u)) and LN(u) so that taking
        # the log of a square and of a square root agree about its content.
        scaled = product.args[0] * value if isinstance(product, sp.Abs) else joined
        if not scaled.is_Add:
            # In a product a fraction stays short, of numerator and denominator at
            # most `_LOG_POWER`, as `648` in `-LN(x/648)`; a longer one reads better as
            # a logarithm of its own.
            short = value.is_Integer or _small_rational(value) or not value.is_Rational
            return joined if short else None
        # A half-weight log of a nonnegative sum represents a modulus.
        # Keep its scale outside instead of distributing the square.
        if scaled.is_nonnegative and weight.is_Rational and weight.q % 2 == 0:
            return None
        if value.is_Integer:
            return joined
        return joined if any(abs(t.as_coeff_Mul()[0]) == 1 for t in scaled.args) else None

    def numeric(power: sp.Basic) -> sp.Basic | None:
        """The number the logarithm of rationals brings to an argument it goes into to
        `power`, a whole one or, under Collect, any small rational, or None where it
        doesn't."""
        if weight == 0 or not (power.is_Integer or fractions and _small_rational(power)):
            return None
        return base**power if _small_power(base, power) else None

    assigned: list[list[sp.Basic]] = [[] for _ in hosts]
    leftover: dict[sp.Basic, sp.Basic] = {}
    for p, c in row.factors:
        found = [
            (sp.S.Zero if fractions else abs(c / m), place)
            for place, (_, m) in enumerate(hosts)
            if admitted(c / m)
        ]
        if found:
            _, place = min(found)
            assigned[place].append(factor(p, c / hosts[place][1]))
        else:
            leftover[p] = c
    # Finish each new product before assigning the rational scale. A change
    # of coordinates can expose content, e.g. (tan(t)-1)/(1+tan(t)^2)
    # becomes (sin(2*t)-cos(2*t)-1)/2. Its 1/2 belongs to the whole row.
    content = {}
    for place, (u, m) in enumerate(hosts):
        product = sp.Mul(u, *assigned[place])
        if assigned[place]:
            product = _compact(product)
        if m < 0 and u.is_nonnegative:
            product, m = 1 / product, -m
        value = written(product)
        if value.is_Add:
            amount, value = rational_content(value)
            if amount != 1:
                _add(content, amount, m)
        hosts[place] = value, m

    valuations = row.rational
    if content:
        for p, k in valuations.atoms:
            _add(content, p, k)
        valuations = _Valuations.of(content)
    weight, base, separate = valuations.product()
    terms.append(separate)
    for _, place in sorted(
        (sp.S.Zero if fractions else abs(weight / m), place)
        for place, (_, m) in enumerate(hosts)
    ):
        u, m = hosts[place]
        value = numeric(weight / m)
        if value is not None and (scaled := argument(u, value, m)) is not None:
            hosts[place] = written(scaled), m
            weight = sp.S.Zero
            break
    terms.extend(m * logarithm(u) for u, m in hosts)

    def group(members: dict[sp.Basic, sp.Basic], k: sp.Basic) -> sp.Basic:
        return _compact(sp.Mul(*(factor(p, c / k) for p, c in members.items())))

    while leftover:
        host = min(
            leftover,
            key=lambda p: (abs(leftover[p]), bool(leftover[p] < 0), sp.default_sort_key(p)),
        )
        # Membership depends on the absolute ratio alone. In particular
        # the host always belongs (power one). Choose the orientation once,
        # counting the rational only if it can join.
        step = abs(leftover[host])
        members = {
            p: c for p, c in leftover.items()
            if admitted(c / step)
        }
        for p in members:
            del leftover[p]

        negative = all(c < 0 for c in members.values())
        k = -step if negative and weight <= 0 else step
        factors = group(members, k)
        value = numeric(weight / k)
        if value is not None and (joined := argument(factors, value, k)) is not None:
            weight = sp.S.Zero
        else:
            if negative and k > 0:
                k = -k
                factors = group(members, k)
            joined = factors
        terms.append(k * logarithm(written(joined)))
    if weight != 0 and fractions and _small_power(base, weight):
        q = sp.Rational(weight).q
        terms.append(sp.log(base ** (weight * q)) / q)
    elif weight != 0:
        terms.append(weight * sp.log(base))
    return terms


def _compact(product: sp.Basic) -> sp.Basic:
    """Choose a shorter polynomial only after the row has cancelled.

    The same choice applies whether the positive factors are on their
    own or accompany an unknown phase. Retain repeated factors as powers.
    """
    if (
        product.is_Mul and all(f.is_Add or f.is_Rational for f in product.args)
        and sp.count_ops(product) <= _LOG_FACTORED and expands_within_reach(product)
    ):
        expanded = sp.expand_mul(product, deep=False)
        if sp.count_ops(expanded) < sp.count_ops(product):
            return expanded
    return product


def _ranked(argument: sp.Basic) -> tuple[int, tuple]:
    """How an argument of unknown sign ranks to take positive bases: highest degree
    first, then by sympy's order."""
    return -_degree(argument), sp.default_sort_key(argument)


def _extracted_power(argument: sp.Basic, branch: Branch) -> tuple[sp.Basic, sp.Basic] | None:
    """`(z, k)`, if `argument` is `z^k` and its logarithm splits as `k*LN(z)`.

    Use `k*LN(x) = LN(x^k)` for rational `k` and nonnegative `x` where defined,
    and for principal powers when `-1 < k < 1`. An even power of a real `x` equals that power of
    its absolute value, so it is split too: `LN(x^2)` is `2*LN(ABS(x))` and `LN(x^(-2))`
    is `-2*LN(ABS(x))`, following the original.

    A product that is a power as a whole counts as one. In particular
    `LN(4*x^2)` is `2*LN(2*ABS(x))`. The split already exposed polynomial
    powers and collected rational powers in their own coordinates.

    Branch Any allows a rational exponent on any base.
    """
    if argument.is_Mul:
        power = _whole_power(argument)
        if power is None:
            return None
        base, exponent = power
    elif argument.is_Pow:
        base, exponent = argument.args
    else:
        return None
    if not exponent.is_Rational:
        return None
    if branch is Branch.ANY or -1 < exponent < 1 or base.is_nonnegative:
        return base, exponent
    if exponent.is_Integer and exponent.is_even and real_where_defined(base):
        return _magnitude(base), exponent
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
    bound = _RATIO_BITS if min(abs(argument.p), argument.q) > 1 else _LOG_BITS
    return bits * abs(power.p) <= bound


#: The largest numerator or denominator of a rational the logarithm's power rule takes.
_LOG_POWER = 1000

#: The largest power of a number, in bits, the logarithm's power rule builds.
_LOG_BITS = 4096

# A smooth fraction fitting this many bits per side can always be rebuilt
# after division into primes. The largest exponent is bounded by the side's
# bit length and summing the prime bit lengths costs at most twice that.
_RATIO_BITS = min(_LOG_POWER, _LOG_BITS // 4)
