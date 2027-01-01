"""Finite polynomial views of a factored scalar.

The source of a coordinate and its place in a monomial are separate. A
coordinate can stand for a variable, a root of it, a finished call, or an
entire coefficient. Only the table knows those values. The polynomial ring
uses rational coefficients unless the caller specifies a bounded algebraic
extension. It sees only nonnegative powers of formal indeterminates. In
particular, no assumption or evaluation method of a call can influence
division. The ring is scratch space for one calculation.

Variable dependence orders the rows of a sum. It need not agree with
polynomial dependence. In x + x*SIN(x) + y*SIN(x), both x and SIN(x) belong
in the row keys, but SIN(x) is a second indeterminate. Polynomial division
in x is inapplicable if the denominator or numerator depends on that name.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from math import comb, prod

import sympy as sp
from sympy.core.cache import cacheit
from sympy.core.mul import _keep_coeff
from sympy.polys.rings import PolyElement, PolyRing

from rederive.engine import reach, sealing
from rederive.engine.expanding import _BOUND
from rederive.engine.exponentials import is_exponential, primitive_power
from rederive.engine.generators import (
    has_symbols, is_kernel, is_polynomial_operation, monic_reduced, operands, square_of,
)
from rederive.engine.reach import EXPANSION, POWER_BITS, expanded_terms
from rederive.engine.sealing import Sealed, kernel_of, variables
from rederive.engine.signs import real_where_defined

__all__ = [
    "Calls",
    "Coordinate",
    "bounded_dense",
    "bounded_polynomial",
    "cofactors",
    "collect",
    "depends",
    "exact_quotient",
    "factorization",
    "factors_reduced",
    "reduced_fraction",
    "support",
]


class OutsideRing(Exception):
    """Keep the original factors when this view cannot represent the calculation."""


# A ring is shared only by arity. Its symbols never carry user data.
_RANK = 64
_DEGREE = EXPANSION


@cacheit
def _name(i: int) -> sp.Symbol:
    return sp.Symbol(f"_t{i}")


@cacheit
def _ring(n: int) -> PolyRing:
    return PolyRing(tuple(map(_name, range(n))), sp.QQ)


def _size(value: sp.Expr) -> tuple[int, int]:
    """Bound total degree and bits of rational coefficients before expanding.

    For a sum use a common denominator and add one bit per addition. For a
    product the product of the sums of absolute coefficients is a bound.
    """
    if value.is_Symbol:
        return 1, 1
    if value.is_Rational:
        return 0, max(abs(value.p).bit_length(), value.q.bit_length())
    if value.is_Pow and value.exp.is_Integer and value.exp > 0:
        degree, bits = _size(value.base)
        return degree * int(value.exp), bits * int(value.exp)
    if value.is_Add or value.is_Mul:
        degrees, bits = zip(*map(_size, value.args))
        if value.is_Add:
            return max(degrees), sum(bits) + len(bits) - 1
        return sum(degrees), sum(bits)
    raise OutsideRing


def bounded_polynomial(value: sp.Expr, terms: int = EXPANSION) -> bool:
    """Whether a calculation fits before expanding, in formal coordinates."""
    if len(value.free_symbols) > _RANK:
        return False
    try:
        degree, bits = _size(value)
    except OutsideRing:
        return False
    return (
        degree <= _DEGREE and bits <= POWER_BITS
        and expanded_terms(value) <= min(terms, reach.EXPANSION)
    )


def _polynomial(value: sp.Expr, ring: PolyRing) -> PolyElement:
    if not bounded_polynomial(value):
        raise OutsideRing
    return ring.from_expr(value)


# Long division can be much larger than either polynomial, even when
# dividing by a monic polynomial. Limit the generated rows separately.
_DIVISION = 2048


def _divide(top: PolyElement, bottom: PolyElement) -> tuple[PolyElement, PolyElement]:
    """Bound lexicographic division before starting it.

    Each replacement of a leading monomial reduces its weight by at least
    one. All possible descendants of a term are products of the remaining
    monomials of the divisor, with repetition, up to that many steps.
    """
    if not bottom or len(top) > _DIVISION:
        raise OutsideRing
    lead = bottom.LM
    depth = 1  # Even a monomial divisor can enlarge a rational coefficient.
    if len(bottom) > 1:
        # We use lexicographic division. Assign weights so that replacing
        # the leading monomial decreases the weight by at least one.
        # For a monic polynomial in x this simply counts powers of x.
        weights = [0] * len(lead)
        for i in reversed(range(len(lead))):
            for m in bottom:
                if m[:i] == lead[:i] and m[i] < lead[i]:
                    excess = sum(w * (a - b) for w, a, b in zip(weights[i+1:], m[i+1:], lead[i+1:]))
                    weights[i] = max(weights[i], excess // (lead[i] - m[i]) + 1)
        choices = len(bottom) - 1
        size = depth = 0
        for powers in top:
            steps = 1 + sum(w * (a - b) for w, a, b in zip(weights, powers, lead))
            if steps > 0 and all(a >= b for a, b in zip(powers, lead)):
                depth = max(depth, steps)
                if depth > _DIVISION:
                    raise OutsideRing
                size += comb(steps + choices, choices)
            else:
                size += 1
            if size > _DIVISION:
                raise OutsideRing
    degree, bits = _extent(bottom)
    initial, width = _extent(top)
    if initial + depth * (degree - sum(lead)) > _DEGREE:
        raise OutsideRing
    if width + depth * (bits * 2 + 1) > POWER_BITS:
        raise OutsideRing
    return top.div(bottom)


def _extent(poly: PolyElement) -> tuple[int, int]:
    """Degree and coefficient size in the declared ground field."""
    degree = width = 0
    for powers, amount in poly.items():
        degree = max(degree, sum(powers))
        if poly.ring.domain == sp.QQ:
            parts = (amount,)
        elif poly.ring.domain == sp.QQ_I:
            parts = (amount.x, amount.y)
        else:
            parts = amount.to_list()
        width += sum(
            max(int(c.numerator).bit_length(), int(c.denominator).bit_length()) + 1
            for c in parts
        )
    return degree, width


def bounded_dense(poly: PolyElement) -> bool:
    """Can a dense polynomial algorithm store the full coefficient box?"""
    return prod(d + 1 for d in poly.degrees()) <= _DIVISION


def _without_monomial(poly: PolyElement) -> tuple[tuple[int, ...], PolyElement]:
    """Strip monomial content before a potentially dense calculation.

    The degree of each factor in each variable is bounded by the degree
    of the shifted polynomial in that variable. SymPy's gcd computes
    both cofactors, so this bounds the coefficient box of each result.
    """
    shift = tuple(map(min, zip(*poly)))
    if any(shift):
        subtract = poly.ring.monomial_ldiv
        poly = poly.new([(subtract(m, shift), k) for m, k in poly.items()])
    if not bounded_dense(poly):
        raise OutsideRing
    if 2 * (_extent(poly)[1] + sum(poly.degrees())) > POWER_BITS:
        raise OutsideRing
    return shift, poly


def _real_divisor(
    top: PolyElement, bottom: PolyElement
) -> tuple[PolyElement, PolyElement, PolyElement]:
    """Cancel only real factors when a Gaussian numerator has a real denominator.

    A real polynomial divides A+i*B exactly when it divides both A and B.
    Intersect the three factors over QQ. This keeps the denominator real
    and avoids a multivariate gcd over the Gaussian rationals.
    """
    ring = top.ring
    rational = _ring(ring.ngens)
    real = rational.from_dict({m: c.x for m, c in top.items()})
    imaginary = rational.from_dict({m: c.y for m, c in top.items()})
    denominator = rational.from_dict({m: c.x for m, c in bottom.items()})
    common = denominator
    for part in sorted((real, imaginary), key=len):
        if part:
            common = common.gcd(part)
            if common.is_ground:
                return ring.one, top, bottom
    common = common.set_ring(ring)
    return common, top.exquo(common), bottom.exquo(common)


def _cofactors(
    top: PolyElement, bottom: PolyElement
) -> tuple[PolyElement, PolyElement, PolyElement]:
    if not bottom:
        raise OutsideRing
    ring = top.ring
    # A monomial gcd needs no dense conversion or polynomial division.
    left = right = ring.zero_monom
    if len(top) > 1 and len(bottom) > 1:
        left, top = _without_monomial(top)
        right, bottom = _without_monomial(bottom)
    if ring.domain == sp.QQ_I and all(not c.y for c in bottom.values()):
        common, a, b = _real_divisor(top, bottom)
    else:
        common, a, b = top.cofactors(bottom)
    if any(left) or any(right):
        shift = ring.monomial_gcd(left, right)
        common = common.mul_monom(shift)
        a = a.mul_monom(ring.monomial_ldiv(left, shift))
        b = b.mul_monom(ring.monomial_ldiv(right, shift))
    if common.ring.domain != sp.QQ and not bottom.as_expr().has(sp.I):
        # Don't leave a new imaginary unit in a previously real denominator.
        if common.as_expr().has(sp.I):
            raise OutsideRing
    return common, a, b


def _generators(
    parts: Sequence[sp.Expr], extension: tuple[sp.Expr, ...] = (), *, fractions: bool = False
) -> tuple[tuple[sp.Expr, ...], dict[sp.Expr, sp.Symbol]]:
    """One exact name per leaf, shared by comparison and cancellation."""
    # In a polynomial calculation a reciprocal is just another coefficient.
    # This still recognizes x - r in x - r + (x - r)/d without clearing d.
    leaves = set()
    for part in parts:
        walk = sp.preorder_traversal(part)
        for node in walk:
            if fractions and node.is_Pow and node.exp.is_Integer:
                continue
            if not is_polynomial_operation(node):
                walk.skip()
                if not node.is_Rational:
                    leaves.add(node)
    if len(leaves) > _RANK:
        raise OutsideRing
    values = tuple(sp.ordered(leaves.difference(extension)))
    if not values:
        raise OutsideRing
    return values, dict(zip(values, map(_name, range(len(values)))))


@cacheit
def _fraction(formal: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Clear denominators once for the same arithmetic on formal indeterminates.

    Only the immutable expressions are shared. Each caller builds its own ring
    elements and interprets the names in its own coordinate table.
    """
    return sp.fraction(sp.together(formal))


def _ratio(value: sp.Expr) -> tuple[tuple[sp.Expr, ...], PolyElement, PolyElement]:
    """Clear denominators in the formal ring shared by both sides."""
    values, names = _generators((value,), fractions=True)
    ring = _ring(len(values))
    parts = _fraction(value.xreplace(names))
    top, bottom = (_polynomial(p, ring) for p in parts)
    if not bottom:
        raise OutsideRing
    return values, top, bottom


def reduced_fraction(value: sp.Expr) -> sp.Expr:
    """Collect a quotient in its visible generators, within polynomial reach."""
    try:
        values, top, bottom = _ratio(value)
        if not top:
            return sp.S.Zero
        if len(bottom) == 1:
            return value
        _, top, bottom = _cofactors(top, bottom)
        return top.as_expr(*values) / bottom.as_expr(*values)
    except (OutsideRing, ValueError, sp.PolynomialError):
        return value


def support(
    value: sp.Expr, axes: Collection[sp.Expr]
) -> tuple[frozenset, frozenset] | None:
    """Monomials in the selected generators of a reduced rational function.

    Keep the remaining indeterminates in the coefficients. Projecting
    *after* reduction makes the support independent of a common denominator
    or a cancelled factor. No expression is written back from this view.
    """
    if not axes or value.is_Rational:
        unit = frozenset({()})
        return unit if value != 0 else frozenset(), unit
    try:
        values, top, bottom = _ratio(value)
        indices = [(i, base) for i, base in enumerate(values) if base in axes]
        if any(bottom.degree(i) and top.degree(i) for i, _ in indices):
            _, top, bottom = _cofactors(top, bottom)

        # A monomial denominator shifts the exponents. Thus a/s + b/c
        # has two Laurent monomials even when written as (ac+bs)/(sc).
        shifts = [(base, i, min(m[i] for m in bottom)) for i, base in indices]

        def project(p: PolyElement) -> frozenset:
            return frozenset(
                tuple((base, m[i] - k) for base, i, k in shifts if m[i] != k) for m in p
            )

        return project(top), project(bottom)
    except (OutsideRing, ValueError, sp.PolynomialError):
        return None


def _pair(
    a: sp.Expr, b: sp.Expr, extension: tuple[sp.Expr, ...]
) -> tuple[tuple[sp.Expr, ...], PolyElement, PolyElement]:
    """Two elements of the same ring, with explicit numeric extensions."""
    values, names = _generators((a, b), extension)
    # Measure before constructing a number field or expanding a power.
    left, right = a.xreplace(names), b.xreplace(names)
    if extension:
        constants = {x: _name(i) for i, x in enumerate(extension, len(values))}
        if not all(bounded_polynomial(p.xreplace(constants)) for p in (left, right)):
            raise OutsideRing
        field = sp.QQ_I if extension == (sp.I,) else sp.QQ.algebraic_field(*extension)
        ring = PolyRing(tuple(names.values()), field)
        top, bottom = ring.from_expr(left), ring.from_expr(right)
    else:
        ring = _ring(len(values))
        top, bottom = _polynomial(left, ring), _polynomial(right, ring)
    if not bottom:
        raise OutsideRing
    return values, top, bottom


@cacheit
def cofactors(
    a: sp.Expr, b: sp.Expr, extension: tuple[sp.Expr, ...] = ()
) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """Return g, a/g and b/g together. None declines the entire calculation."""
    try:
        values, top, bottom = _pair(a, b, extension)
        common, left, right = _cofactors(top, bottom)
        if common.is_ground:
            return sp.S.One, a, b
        return common.as_expr(*values), left.as_expr(*values), right.as_expr(*values)
    except (OutsideRing, ValueError, sp.PolynomialError):
        return None


def factors_reduced(
    a: sp.Expr, b: sp.Expr, extension: tuple[sp.Expr, ...] = ()
) -> tuple[sp.Expr, sp.Expr] | None:
    """Cancel only a nonconstant factor, preserving the input factors otherwise."""
    result = cofactors(a, b, extension)
    return result[1:] if result and result[0] != 1 else None


def exact_quotient(
    a: sp.Expr, b: sp.Expr, extension: tuple[sp.Expr, ...] = ()
) -> sp.Expr | None:
    """Divide in the declared ring, without adjoining a new inverse."""
    try:
        values, top, bottom = _pair(a, b, extension)
        result, rest = _divide(top, bottom)
        return None if rest else result.as_expr(*values)
    except (OutsideRing, ValueError, sp.PolynomialError):
        return None


def factorization(value: sp.Expr) -> tuple[sp.Rational, list[tuple[sp.Expr, int]]] | None:
    """Factor a rational function over QQ. Denominator powers are negative.

    Factorization can use dense intermediate polynomials. Bound the full
    coefficient box before invoking it. A sum of fractions and the same
    rational function over one denominator must give the same powers.
    """
    try:
        values, top, bottom = _ratio(value)
        if not top:
            return None
        if bottom.is_ground and max(map(sum, top)) < 2:
            return None
        unit = sp.S.One
        powers = {}
        for part, sign in ((top, 1), (bottom, -1)):
            if not bounded_dense(part):
                return None
            coefficient, factors = part.factor_list()
            unit *= sp.QQ.to_sympy(coefficient)**sign
            for factor, exponent in factors:
                powers[factor] = powers.get(factor, 0) + sign * exponent
        return unit, [(p.as_expr(*values), n) for p, n in powers.items() if n]
    except (OutsideRing, ValueError, sp.PolynomialError):
        return None


def depends(value: sp.Basic, generator: sp.Basic) -> bool:
    """Free occurrence, including the variables of a sealed call."""
    if isinstance(generator, sp.Symbol) and not isinstance(generator, Sealed):
        return generator in variables(value)
    if value.has(generator):
        return True
    if is_exponential(generator):
        # Exponentials of one base make a single multiplicative group.
        # Key the row by the whole monomial, so products from different
        # axes combine before their coefficients are divided.
        base, _ = primitive_power(generator)
        return any(
            is_exponential(part) and primitive_power(part)[0] == base
            for part in operands([value])
        )
    inner = kernel_of(generator)
    return any(
        isinstance(s, Sealed) and s.kernel.has(inner) for s in value.free_symbols
    )


class Coordinate(Sealed):
    """A formal name owned by the caller of the arithmetic writer.

    Its kernel supplies ordering and assumptions only. It must survive
    until its owner reads the resulting rows, even if a nested operand
    has a sealed call with the same kernel.
    """

    __slots__ = ()

    @classmethod
    def column(
        cls, term: sp.Expr, *names: sp.Symbol
    ) -> tuple[sp.Rational, sp.Expr, sp.Expr]:
        """Split a term into its rational weight, monomial and formal part.

        A linear combination of coordinates with the same monomial
        is one coefficient row, however many names its basis needs.
        """
        weight, product = term.as_coeff_Mul(rational=True)
        return weight, *product.as_independent(*(names or (cls,)), as_Add=False)

    @classmethod
    def one_row(cls, terms: Sequence[sp.Expr]) -> bool:
        """Whether the terms are linear in formal names with one monomial."""
        if not terms[0].has(cls):
            return False
        monomial = None
        for term in terms:
            _, factor, entry = cls.column(term)
            if monomial is not None and factor != monomial:
                return False
            # Some columns may already have been collected as a sum.
            if not all(
                isinstance(t.as_coeff_Mul()[1], cls) for t in sp.Add.make_args(entry)
            ):
                return False
            monomial = factor
        return True


class Calls:
    """Intern operands by value without distributing their displayed factors.

    Exact polynomial arguments have coefficient maps as keys. Other arguments
    compare structurally. The writer, logarithms and frequency calculation
    share this table, but each operation owns its temporary indeterminates.

    Construction belongs to the caller. A name records the identity
    of a finished operand, independently of how the caller obtained it.
    """

    def __init__(self) -> None:
        self.arguments = {}
        self.axes = {}
        self.calls = {}
        self._polynomials = {}

    def _value(self, arg: sp.Basic) -> tuple | None:
        if not (arg.is_Add or arg.is_Mul or arg.is_Pow):
            return None
        if arg not in self._polynomials:
            value = None
            if has_symbols(arg) and not arg.has(*_BOUND):
                try:
                    symbols, names = _generators((arg,))
                    poly = _polynomial(arg.xreplace(names), _ring(len(symbols)))
                    if poly:
                        value = symbols, poly
                except OutsideRing:
                    pass
            self._polynomials[arg] = value
        return self._polynomials[arg]

    def argument(self, arg: sp.Basic) -> sp.Basic:
        value = self._value(arg)
        if value is None:
            return arg
        symbols, poly = value
        return self.arguments.setdefault((symbols, frozenset(poly.items())), arg)

    def multiple(self, arg: sp.Basic) -> sp.Basic:
        """Express proportional arguments as multiples of a common operand.

        Compare the monic polynomials before naming the terms inside an
        angle. For example x*(y+1)+y+1 and 2*x*y+2*x+2*y+2 need one axis.
        Only the computation uses this representative. A call may retain
        its own factors when written.
        """
        value = self._value(arg)
        if value is None:
            return arg
        symbols, poly = value
        key = symbols, frozenset(poly.monic().items())
        scale, axis = self.axes.setdefault(key, (poly.LC, self.argument(arg)))
        return sp.Rational(poly.LC / scale) * axis

    def intern(self, value: sp.Basic) -> sp.Basic:
        if isinstance(value, Coordinate) or not is_kernel(value):
            return value
        inner = kernel_of(value)
        if inner.is_Atom or sealing.kind(inner) in (sealing.ANSWER, sealing.CALCULUS):
            return value
        if not isinstance(inner, (sp.Function, sp.Pow)) or not has_symbols(inner):
            return value
        args = inner.args
        if isinstance(inner, sp.Pow) and inner.base.is_Rational and is_exponential(inner):
            args = primitive_power(inner)
            if value is inner and args != inner.args:
                value = sp.Pow(*args)
        key = isinstance(value, Sealed), inner.func, tuple(map(self.argument, args))
        return self.calls.setdefault(key, value)

    def complementary(self, total: sp.Add, write: Callable) -> sp.Expr:
        """Gather the coefficients of complementary arcs before choosing a
        main generator. Otherwise ASIN(x) can be a row key while ACOS(x)
        stands among its free terms. Each coefficient is a smaller sum,
        with its arc removed. Close matching rows in all the pairs at once.
        """
        if not total.has(Sealed, sp.asin, sp.acos, sp.atan):
            return total
        columns = {}
        for term in total.args:
            factors = sp.Mul.make_args(term)
            for i, factor in enumerate(factors):
                arc = kernel_of(factor)
                if isinstance(arc, (sp.asin, sp.acos, sp.atan)):
                    key = arc.func, self.argument(arc.args[0])
                    coefficient = sp.Mul(*factors[:i], *factors[i + 1 :])
                    columns.setdefault(key, {})[term] = (factor, coefficient)
        removed = set()
        joined = []
        for (head, arg), left in columns.items():
            if head is sp.acos or left.keys() <= removed:
                continue
            angle = sp.pi / 2
            if head is sp.asin:
                right = columns.get((sp.acos, arg))
            else:
                # Only rational arctangents have their own exact sum algorithm.
                if arg.is_Rational:
                    continue
                reciprocal = self.argument(1 / arg)
                right = columns.get((sp.atan, reciprocal))
                if not right or left is right:
                    continue
                # ATAN(u) + ATAN(1/u) has the sign of real u. Zero is
                # already excluded by 1/u. For complex u the rule fails.
                u = min(
                    (arg, reciprocal),
                    key=lambda a: (
                        sp.denom(a) != 1,
                        sp.default_sort_key(sp.numer(a)),
                        sp.default_sort_key(sp.denom(a)),
                    ),
                )
                if not real_where_defined(u):
                    continue
                if not u.is_nonnegative:
                    angle *= sp.sign(u)
            if not right:
                continue
            # A product containing both arcs is not linear in the pair.
            # A term already used for a different pair cannot count again.
            available = (left.keys() ^ right.keys()) - removed
            sides = [
                {term: entry for term, entry in column.items() if term in available}
                for column in (left, right)
            ]
            if not all(sides):
                continue
            a, b = (
                write(sp.Add(*(coefficient for _, coefficient in side.values())))
                for side in sides
            )
            shared = set(sp.Add.make_args(a)).intersection(sp.Add.make_args(b))
            if not shared:
                continue
            amount = sp.Add(*shared)
            joined.append(write(amount * angle))
            for side, coefficient in zip(sides, (a, b)):
                removed.update(side)
                if coefficient != amount:
                    arc, _ = next(iter(side.values()))
                    joined.append(write((coefficient - amount) * arc))
        if not removed:
            return total
        return sp.Add(*joined, *(term for term in total.args if term not in removed))


class _Rows:
    """The columns of one sum. A row is keyed by powers of dependent names."""

    def __init__(self, generator: sp.Expr, order: int) -> None:
        self.generator = generator
        self.order = order
        self.names: dict[sp.Expr, sp.Symbol] = {}
        self.values: list[sp.Expr] = []
        self.keys: set[int] = set()
        self.relations: list[tuple[sp.Symbol, int, sp.Expr]] = []
        self.main = self._column(generator ** sp.Rational(1, order), True)

    def _column(self, value: sp.Expr, dependent: bool) -> sp.Expr:
        if value.is_Rational:
            return value
        if value not in self.names:
            i = len(self.values)
            if i >= _RANK:
                raise OutsideRing
            self.values.append(value)
            name = self.names[value] = _name(i)
            if dependent:
                self.keys.add(i)
                square = square_of(value, self.lower)
                if square is not None:
                    self.relations.insert(0, (name, 2, square))
        return self.names[value]

    def lower(self, value: sp.Expr, *, full: bool = False) -> sp.Expr:
        """Keep a maximal coefficient intact, even inside a power.

        Thus (x + a + b)^60 has only two coordinates, x and the whole a+b.
        """
        if value == self.generator:
            return _name(0)**self.order
        if value.is_Add or value.is_Mul:
            active, free = [], []
            for part in value.args:
                if full or depends(part, self.generator):
                    active.append(self.lower(part, full=full))
                elif part.is_Rational and value.is_Mul:
                    active.append(part)
                else:
                    free.append(part)
            if free:
                scale, coefficient = value.func(*free).as_coeff_Mul(rational=True)
                active.append(scale * self._column(coefficient, False))
            return value.func(*active)
        if value.is_Pow:
            base, power = value.args
            if power.is_Rational and abs(power.p) > _DEGREE:
                raise OutsideRing
            if base == self.generator and power.is_Rational:
                exponent = self.order * power
                if exponent.is_Integer:
                    return self.main**exponent
            if power.is_Integer:
                return self.lower(base, full=full)**power
            if power.is_Rational and power > 0 and base.free_symbols:
                root = base ** sp.Rational(1, power.q)
                if root not in self.names:
                    name = self._column(root, True)
                    d = self.lower(base, full=full)
                    self.relations.insert(0, (name, power.q, d))
                return self.names[root] ** power.p
            if power.is_Rational and power < 0:
                # The denominator belongs to this region even when its
                # radicand is not a free generator.
                return 1 / self._column(base ** -power, True)
        return self._column(value, depends(value, self.generator))

    def fractional(
        self, base: sp.Expr, entries: list[tuple[sp.Expr, sp.Rational]]
    ) -> sp.Expr:
        """One Laurent column, whose exponents agree modulo the integers.

        Use the most negative power as a common factor. Only integer
        powers of the base remain in the coefficient. In particular
        x²/d^(3/2) + 1/d^(1/2) has coefficient x²+d in front of d^(-3/2).
        Each exact division raises the valuation by one. Stop when the
        pole is gone, without dividing by anything new.
        """
        orders = {e for _, e in entries}
        initial = power = min(orders)
        gap = max(orders) - initial
        if gap > _DEGREE:
            raise OutsideRing
        d = self.lower(base, full=True)
        coefficient = sp.Add(*(
            self.lower(term, full=True) * d**(e - power) for term, e in entries
        ))
        top, bottom = sp.fraction(sp.together(coefficient))
        ring = _ring(len(self.values))
        numerator = _polynomial(top, ring)
        denominator = _polynomial(bottom, ring)
        divisor = _polynomial(d, ring)
        if not denominator or not divisor or divisor.is_ground:
            raise OutsideRing
        while numerator and power < 0:
            quotient, rest = _divide(numerator, divisor)
            if rest:
                # Combine adjacent orders. Across a gap, retain separate
                # powers if both the original pole and higher orders
                # survived. Expanding d**k would only fill in the gap.
                if quotient and power == initial and gap >= len(orders):
                    raise OutsideRing
                break
            numerator = quotient
            power += 1
        return (numerator.as_expr(*self.values) * base**power
                / denominator.as_expr(*self.values))

    def rows(self, polynomial: PolyElement) -> dict[tuple[int, ...], sp.Expr]:
        """Read sparse coefficients without reconstructing the expanded sum."""
        groups = {}
        keys = sorted(self.keys)
        for powers, amount in polynomial.items():
            key = tuple(powers[i] for i in keys)
            coefficient = _keep_coeff(
                sp.QQ.to_sympy(amount),
                sp.Mul(*(self.values[i]**n for i, n in enumerate(powers)
                         if n and i not in self.keys)),
            )
            groups.setdefault(key, []).append(coefficient)
        return {key: sp.Add(*parts) for key, parts in groups.items()}

    def terms(
        self, polynomial: PolyElement, denominator: sp.Expr, write: Callable
    ) -> tuple[list[sp.Expr], sp.Expr]:
        keys = sorted(self.keys)
        terms = []
        constant = sp.S.Zero
        for powers, coefficient in self.rows(polynomial).items():
            if not any(powers):
                constant += coefficient / denominator
                continue
            monomial = sp.Mul(*(self.values[i]**n for i, n in zip(keys, powers) if n))
            term = write(monomial * (coefficient / denominator))
            # The map out of the ring can kill a coordinate. For
            # example exp(t)*exp(-t) has degree zero in t. Its
            # coefficient joins every other contribution of degree
            # zero before constructing the next variable's rows.
            if depends(term, self.generator):
                terms.append(term)
            else:
                constant += term
        return terms, constant

    def quotient(self, total: sp.Expr, write: Callable) -> tuple[list[sp.Expr], sp.Expr]:
        """Divide only in a free indeterminate, with a rational leading unit.

        A leading parameter could introduce a pole. In that case retain the
        polynomial part supplied by the input. Preserve the factors of the
        denominator unless a polynomial gcd actually cancelled one.
        """
        top, bottom = _fraction(total) if total.has(sp.Pow) else (total, sp.S.One)
        ring = _ring(len(self.values))
        numerator = _polynomial(top, ring)
        if self.relations:
            reduced = monic_reduced(numerator.as_expr(), self.relations)
            if reduced is None:
                raise OutsideRing
            numerator = _polynomial(reduced, ring)
        if bottom.is_Rational:
            return self.terms(numerator, bottom, write)
        denominator = _polynomial(bottom, ring)
        if not denominator:
            raise OutsideRing
        common, left, right = _cofactors(numerator, denominator)
        if not common.is_ground:
            numerator, denominator = left, right
            bottom = denominator.as_expr()
        if denominator.is_ground:
            return self.terms(numerator, bottom, write)
        # A leading coefficient shared by the entire denominator is
        # already nonzero on the input domain. Divide by the monic part
        # and keep that coefficient under the quotient as well.
        n = denominator.degree()
        lead = ring.from_dict({
            (0, *powers[1:]): k for powers, k in denominator.items() if powers[0] == n
        })
        divisor, rest = _divide(denominator, lead)
        if rest:
            direct = sp.Add(*(t for t in sp.Add.make_args(total)
                              if not sp.denom(t).has(self.main)))
            quotient = _polynomial(direct, ring)
            remainder = numerator - quotient * denominator
            scale = sp.S.One
        else:
            quotient, remainder = _divide(numerator, divisor)
            scale = lead.as_expr(*self.values)
        terms, constant = self.terms(quotient, scale, write)
        if remainder:
            rest, last = self.terms(remainder, sp.S.One, write)
            factors = [
                _polynomial(base, ring).as_expr(*self.values)**power
                for base, power in (f.as_base_exp() for f in sp.Mul.make_args(bottom))
            ]
            terms.append(write(sp.Add(*rest, last) / sp.Mul(*factors)))
        return terms, constant


def collect(
    terms: Sequence[sp.Expr], generator: sp.Expr, order: int, write: Callable
) -> tuple[list[sp.Expr], sp.Expr] | None:
    """The nonconstant rows and the constant to combine with the free terms."""
    # Separate the fractional columns before division, so that a pole in
    # one coefficient does not suppress collection in neighboring rows.
    columns = {}
    factors = [sp.Mul.make_args(term) for term in terms]
    for row in factors:
        for f in row:
            if f.is_Pow and f.exp.is_Rational and f.exp.q > 1 and f.exp < 0:
                if f.base.free_symbols and f.base != generator:
                    columns.setdefault((f.base, f.exp % 1), [])
    ordinary, collected = [], []
    for term, row in zip(terms, factors):
        for i, f in enumerate(row):
            if columns and f.is_Pow and f.exp.is_Rational:
                entries = columns.get((f.base, f.exp % 1))
                if entries is not None:
                    entries.append((term, sp.Mul(*row[:i], *row[i+1:]), f.exp))
                    break
        else:
            ordinary.append(term)
    for (base, _), entries in columns.items():
        if len(entries) > 1:
            try:
                value = _Rows(generator, 1).fractional(
                    base, [(c, e) for _, c, e in entries]
                )
            except OutsideRing:
                pass
            else:
                collected.append(write(value))
                continue
        collected.extend(term for term, _, _ in entries)
    try:
        table = _Rows(generator, order)
        lowered = list(map(table.lower, ordinary))
        active = []
        for term, value in zip(ordinary, lowered):
            # Divide only a rational function of the selected variable.
            # When other coordinates depend on it, collect the polynomial
            # terms independently of the poles.
            if len(table.keys) > 1 and any(
                p.exp.is_negative for p in value.atoms(sp.Pow)
            ):
                collected.append(term)
            else:
                active.append(value)
        rows, constant = table.quotient(sp.Add(*active), write)
    except OutsideRing:
        return None
    return [*rows, *collected], constant
