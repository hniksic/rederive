"""Numbers built from square roots, written in one form.

A number made of rationals by arithmetic and square roots, multiplied out, is a sum of
rationals times square roots of square-free integers, and those roots are independent. So
the sum is the one writing of the value, and it is written whatever its length. The
choices:

* *Multiplied out.* `(1 + SQRT(2))*(1 + SQRT(3))` is `SQRT(6) + SQRT(3) + SQRT(2) + 1`.
* *Rationalized.* `1/(SQRT(5) - 1)` is `SQRT(5)/4 + 1/4`: a denominator is multiplied by
  its conjugate over one root after another, until it is rational.
* *Denested.* The square root of such a sum is written as a sum where its value is that
  of one: `SQRT(5 + 2*SQRT(6))` is `SQRT(3) + SQRT(2)`.
* *One root to a term.* Any other square root of a sum stands in a term of its own, with
  everything else in the term but a rational under it, and the content of the sum taken
  out: `(1 + SQRT(2))*SQRT(1 + SQRT(2))` is `SQRT(5*SQRT(2) + 7)` and `1/SQRT(1 +
  SQRT(2))` is `SQRT(SQRT(2) - 1)`. The square of the term is a sum as above, so that
  such a term has one writing too, whatever roots it was made of.
* *Odd roots.* The odd root of such a sum is taken where the sum is a power of another
  one, but for a rational factor: `(3*SQRT(3) + 5)^(1/3)` is `2^(2/3)*(SQRT(3) + 1)/2`. An
  odd root that is left is no part of such a number, and what stands beside it is written
  without it: a cube root in a denominator stays, and so does a product of cube roots.

A power with too many digits to read stays a power, and so does everything around it, and
a number over more roots than `_MOST_ROOTS`, or with roots nested deeper than
`_MOST_NESTED`, stays as it is.

A power of such a number to a symbolic exponent has one base for all the powers of one
unit (see `power_of_unit`).

The arithmetic is exact. A root sympy proposes is taken where its power gives the radicand
and its sign is proved (see `positivity`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import reduce
from itertools import chain, combinations

import sympy as sp
from sympy.core.cache import cacheit
from sympy.solvers.diophantine.diophantine import diop_DN

from rederive.engine import budget, positivity
from rederive.engine.budget import within
from rederive.engine.expanding import _BOUND
from rederive.engine.reach import POWER_DIGITS, digits
from rederive.engine.to_sympy import replaced_in

__all__ = [
    "factors_with_surds",
    "is_numeric_root",
    "is_surd_number",
    "power_of_unit",
    "surds_written",
]

#: The most independent roots a number may be written over: the primes under its square
#: roots and the roots of sums. It is a sum of up to two to that power terms, 64 here,
#: and a denominator takes as many conjugates.
_MOST_ROOTS = 6

#: The most square roots that may stand in one another. Denesting tries a root beside
#: every product of those already met, and what `sqrtdenest` does with one grows many
#: times over with each root inside it, while many roots side by side cost little.
_MOST_NESTED = 4

#: The most independent roots beside an odd root, and the most the degree of what is
#: factored to take one, that of the field the roots span times the order, may be.
_MOST_BESIDE_ODD = 3
_ODD_DEGREE = 24


class _Unwritten(Exception):
    """What a number can't be written for: it needs too many roots or digits, nests them
    too deep, or divides by zero."""


def _nesting(number: sp.Expr) -> int:
    """How many square roots stand in one another in a number built from them. A root of
    order `2^k` counts for `k`."""
    if isinstance(number, sp.Pow):
        return _nesting(number.base) + number.exp.q.bit_length() - 1
    return max(map(_nesting, number.args), default=0)


def surds_written(expression: sp.Basic) -> sp.Basic:
    """`expression` with every number in it that is built from square roots written (see
    the module's docstring), but for the operands of a head that binds a variable."""
    if not isinstance(expression, sp.Basic) or not any(
        map(is_numeric_root, expression.atoms(sp.Pow))
    ):
        return expression
    return _walked(expression, {})


def _walked(node: sp.Basic, done: dict[sp.Basic, sp.Basic]) -> sp.Basic:
    if node.is_Atom or isinstance(node, _BOUND):
        return node
    found = done.get(node)
    if found is None:
        found = _number(node) if is_surd_number(node) else None
        if found is None:
            found = _with_parts_walked(node, done)
        done[node] = found
    return found


def _with_parts_walked(node: sp.Basic, done: dict[sp.Basic, sp.Basic]) -> sp.Basic:
    written = {
        argument: _walked(argument, done)
        for argument in node.args
        if isinstance(argument, sp.Basic)
    }
    changed = {old: new for old, new in written.items() if new is not old}
    answer = replaced_in(node, changed) if changed else node
    if isinstance(answer, sp.Pow):
        answer = _odd_root(answer)
    if answer.is_Add:
        return sp.Add(*_terms_with_surds(answer))
    if answer.is_Mul:
        return sp.Mul(*factors_with_surds(answer.args))
    return answer


def _terms_with_surds(total: sp.Add) -> Sequence[sp.Expr]:
    """The terms of a sum, its numbers built from square roots taken together as one."""
    surds, others = sp.sift(total.args, is_surd_number, binary=True)
    number = _number(sp.Add(*surds))
    return total.args if number is None else (number, *others)


def factors_with_surds(
    factors: Sequence[sp.Expr], content_out: bool = False
) -> Sequence[sp.Expr]:
    """`factors` with the numbers built from square roots taken together as one, which
    is a rational and a sum with whole coefficients: `(SQRT(5) + 1)*x/4`, two factors,
    since sympy multiplies a number into a sum that stands alone beside it. The rational
    is one over the common denominator, `(2*SQRT(2) + 2)*x/3`, or with `content_out` all
    of the content, `2*(SQRT(2) + 1)*x/(3*y)`. A minus before the sum stays there, and one
    that all its terms have goes there: `-(SQRT(2) + 1)*x`."""
    flat = [part for factor in factors for part in sp.Mul.make_args(factor)]
    surds, others = sp.sift(flat, is_surd_number, binary=True)
    if all(surd.is_Rational for surd in surds):
        return factors
    rationals, roots = sp.sift(surds, lambda surd: surd.is_Rational, binary=True)
    scale = sp.Mul(*rationals)
    number = _number(sp.Mul(abs(scale), *roots))
    if number is None:
        return factors
    sign = sp.sign(scale)
    if not number.is_Add:
        return sign * number, *others
    content, _ = number.primitive()
    outside = content if content_out else sp.Rational(1, content.q)
    if all(term.could_extract_minus_sign() for term in number.args):
        sign, outside = -sign, -outside
    whole = sp.Add(*(term / outside for term in number.args))
    return sign * abs(outside), whole, *others


def is_surd_number(expression: sp.Basic) -> bool:
    """Whether `expression` is made of rationals by arithmetic and square roots, or roots
    of an order that is a power of two."""
    if expression.is_Rational:
        return True
    if isinstance(expression, (sp.Add, sp.Mul)):
        return all(map(is_surd_number, expression.args))
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Rational)
        and expression.exp.q.bit_count() == 1
        and is_surd_number(expression.base)
    )


def is_numeric_root(power: sp.Pow) -> bool:
    """Whether `power` is a root of a number, or a power of one."""
    return bool(
        power.exp.is_Rational and not power.exp.is_Integer and power.base.is_number
    )


@cacheit
def _number(number: sp.Expr) -> sp.Expr | None:
    """A number built from square roots, written, or None where it stays as it is."""

    def written() -> sp.Expr:
        field, element = _over_field(number)
        return field.shown(element)

    return number if number.is_Rational else _attempted(written)


def _attempted(compute: Callable[[], sp.Expr | None]) -> sp.Expr | None:
    """`compute()`, or None where it fails or runs out of work (see
    `budget.NORMALIZING`)."""
    try:
        return within(budget.NORMALIZING, compute)
    except Exception:
        return None


def _over_field(number: sp.Expr) -> tuple[_Field, sp.Expr]:
    """The field spanned by the roots in a number, and the element that the number is."""
    if _nesting(number) > _MOST_NESTED:
        raise _Unwritten
    field = _Field()
    return field, field.value(number)


class _Field:
    """The field spanned by the square roots of a number, as they are met in it.

    An element is a sum of rationals times products of square roots of square-free
    integers and of symbols, each to the first power. A symbol stands for a root of an
    element of the field spanned before it that is no element itself. These products are
    independent, so an element is zero only where the sum is."""

    def __init__(self) -> None:
        #: The integers under the square roots, and the primes in them.
        self.radicands: set[int] = set()
        self.primes: set[int] = set()
        #: The symbols, in the order they were met, and what each is the root of.
        self.squares: dict[sp.Symbol, sp.Expr] = {}

    def size(self) -> int:
        """How many independent roots span the field, at most."""
        return min(len(self.primes), len(self.radicands)) + len(self.squares)

    def value(self, number: sp.Expr) -> sp.Expr:
        """The element that `number` is."""
        if number.is_Rational:
            return number
        if number.is_Add:
            return sp.Add(*map(self.value, number.args))
        if number.is_Mul:
            return reduce(self.times, map(self.value, number.args))
        element = self.value(number.base)
        for _ in range(number.exp.q.bit_length() - 1):
            element = self.root(element)
        return self.power(element, int(number.exp.p))

    # -- arithmetic ---------------------------------------------------------------

    def times(self, *factors: sp.Expr) -> sp.Expr:
        product = sp.expand(sp.Mul(*factors))
        for symbol, square in reversed(self.squares.items()):
            if product.has(symbol):
                reduced = product.replace(
                    lambda e, s=symbol: e.is_Pow and e.base == s,
                    lambda e, s=symbol, u=square: u ** (e.exp // 2) * s ** (e.exp % 2),
                )
                product = sp.expand(reduced)
        return product

    def power(self, element: sp.Expr, exponent: int) -> sp.Expr:
        if exponent < 0:
            element, exponent = self.inverse(element), -exponent
        if exponent == 1:
            return element
        found = sp.S.One
        while exponent:
            if exponent % 2:
                found = self.times(found, element)
            exponent //= 2
            if exponent:
                element = self.times(element, element)
            if max(digits(found), digits(element)) > POWER_DIGITS:
                raise _Unwritten
        return found

    def inverse(self, element: sp.Expr) -> sp.Expr:
        above, norm, _ = self.normed(element)
        return sp.expand(above / norm)

    def normed(self, element: sp.Expr) -> tuple[sp.Expr, sp.Rational, int]:
        """`(c, n, k)` with `element*c` the rational `n`, the product of `2^k` conjugates.
        A sum is multiplied by its conjugate over one root after another, a root before
        those under it."""
        above, norm, steps = sp.S.One, element, 0
        for root in (*reversed(self.squares), *sorted(self.primes, reverse=True)):
            conjugate = norm.xreplace(_flip(norm, root))
            if conjugate != norm:
                above, norm = self.times(above, conjugate), self.times(norm, conjugate)
                steps += 1
        if not norm or not norm.is_Rational:
            raise _Unwritten
        return above, norm, steps

    # -- roots ----------------------------------------------------------------------

    def root(self, element: sp.Expr) -> sp.Expr:
        """The square root of an element, which spans the field further where it is no
        element: neither the root of the element's primitive part, nor that times some of
        the roots the symbols stand for."""
        if element.is_Rational:
            return self._root_of_rational(element)
        if not positivity.positive(self.radical(element)):
            raise _Unwritten
        content, primitive = element.primitive()
        outside = self._root_of_rational(content)
        symbols = list(self.squares)
        for taken in chain.from_iterable(
            combinations(symbols, count) for count in range(len(symbols) + 1)
        ):
            square = self.times(*(self.squares[symbol] for symbol in taken))
            found = self._denested(self.times(primitive, square))
            if found is not None:
                return self.times(outside, found, *taken, self.inverse(square))
        symbol = sp.Dummy("root", positive=True)
        self.squares[symbol] = primitive
        self._bounded()
        return self.times(outside, symbol)

    def _root_of_rational(self, number: sp.Rational) -> sp.Expr:
        if number < 0:
            raise _Unwritten
        root = sp.sqrt(number)
        for radicand in _radicands(root):
            self.radicands.add(radicand)
            self.primes.update(sp.factorint(radicand, limit=_TRIAL_DIVISORS))
        self._bounded()
        return root

    def _bounded(self) -> None:
        if self.size() > _MOST_ROOTS:
            raise _Unwritten

    def _denested(self, element: sp.Expr) -> sp.Expr | None:
        """The root of a positive element where that is an element, or one times a root of
        a square root, else None."""
        if element.is_Rational:
            return self._root_of_rational(element)
        radical = sp.sqrt(self.radical(element))
        found = sp.sqrtdenest(radical)
        known = {self.radical(square) for square in self.squares.values()}
        if found == radical or not is_surd_number(found) or not all(
            power.exp.q == 2 and sp.expand(power.base).primitive()[1] in known
            for power in _roots_of_sums(found)
        ):
            return None
        root = self.value(found)
        proved = self.times(root, root) == element and positivity.positive(found)
        return root if proved else None

    # -- writing ----------------------------------------------------------------------

    def radical(self, element: sp.Expr) -> sp.Expr:
        """An element with the roots its symbols stand for."""
        return element.xreplace(
            {
                symbol: sp.sqrt(self.radical(self.squares[symbol]))
                for symbol in element.free_symbols
            }
        )

    def depth(self, element: sp.Expr) -> int:
        """How deep the roots of an element are nested in one another."""
        return max(
            (1 + self.depth(self.squares[symbol]) for symbol in element.free_symbols),
            default=0,
        )

    def shown(self, element: sp.Expr) -> sp.Expr:
        """An element written, each root of a sum in a term of its own."""
        depth = self.depth(element)
        if not depth:
            return element
        outermost = [s for s in element.free_symbols if self.depth(s) == depth]
        groups: dict[sp.Expr, list[sp.Expr]] = {}
        for term in sp.Add.make_args(element):
            coefficient, roots = term.as_independent(*outermost, as_Add=False)
            groups.setdefault(roots, []).append(coefficient)
        whole = sp.Add(*groups.pop(sp.S.One, []))
        terms = [
            self._as_one_root(sp.Add(*coefficients), roots)
            for roots, coefficients in groups.items()
        ]
        return sp.Add(self.shown(whole), *terms)

    def _as_one_root(self, coefficient: sp.Expr, roots: sp.Expr) -> sp.Expr:
        """An element times a product of symbols, written as a rational times the root of
        its square. A root of a square root, `2^(1/4)`, is a factor like `SQRT(2)`."""
        square = self.times(roots, roots)
        if not (square.is_Add or square.free_symbols):
            return sp.expand(coefficient * sp.sqrt(square))
        content, primitive = self.times(coefficient, coefficient, square).primitive()
        sign = positivity.sign(self.radical(coefficient))
        if not sign:
            raise _Unwritten
        return sign * sp.sqrt(content) * sp.sqrt(self.shown(primitive))


#: The largest divisor sought in an integer under a root, as sympy seeks its squares. What
#: is left is taken for one prime.
_TRIAL_DIVISORS = 2**15


def _flip(element: sp.Expr, root: sp.Symbol | int) -> dict[sp.Expr, sp.Expr]:
    """The conjugation over a symbol, or over the root of a prime: what it negates in
    `element`."""
    if isinstance(root, sp.Symbol):
        return {root: -root}
    return {
        sp.sqrt(radicand): -sp.sqrt(radicand)
        for radicand in _radicands(element)
        if radicand % root == 0
    }


def _radicands(element: sp.Expr) -> set[int]:
    """The integers under the square roots in an element."""
    return {int(power.base) for power in element.atoms(sp.Pow) if power.exp == sp.S.Half}


def _roots_of_sums(number: sp.Expr) -> set[sp.Pow]:
    return {
        power
        for power in number.atoms(sp.Pow)
        if not power.exp.is_Integer and not power.base.is_Rational
    }


# -- odd roots -------------------------------------------------------------------------


@cacheit
def _odd_root(power: sp.Pow) -> sp.Expr:
    """A root whose order has an odd factor `m`, of a number built from square roots,
    without that factor where the number is `r*s^m`, for a rational `r` and an `s` of the
    field it lies in, or else as it is.

    The norm of `r*s^m`, over a field of degree `2^k`, is `r^(2^k)` times an `m`-th power,
    which tells `r` but for an `m`-th power. Then `s` is the root of `X^m - s^m` that is
    in the field. It is real, and a positive number has one real root of an odd order,
    the principal one."""
    base, exponent = power.args
    if not (exponent.is_Rational and is_surd_number(base)) or base.is_Rational:
        return power
    twos = exponent.q & -exponent.q
    order = exponent.q // twos
    if order == 1 or not positivity.positive(base):
        return power

    def taken() -> sp.Expr | None:
        field, element = _over_field(base)
        size = field.size()
        if size > _MOST_BESIDE_ODD or order * 2**size > _ODD_DEGREE:
            return None
        _, norm, steps = field.normed(element)
        scale = abs(norm) ** pow(2**steps, -1, order)
        root = _root_in_field(field, sp.expand(element / scale), order)
        if root is None:
            return None
        rest = _number(field.shown(root) ** sp.Rational(exponent.p, twos))
        return None if rest is None else scale**exponent * rest

    found = _attempted(taken)
    return power if found is None else found


def _root_in_field(field: _Field, element: sp.Expr, order: int) -> sp.Expr | None:
    """The real root of odd `order` of a positive element, where it is an element."""
    unknown = sp.Dummy("root")
    roots = [sp.sqrt(radicand) for radicand in sorted(field.radicands)]
    roots += [field.radical(symbol) for symbol in field.squares]
    _, factors = sp.factor_list(
        unknown**order - field.radical(element), unknown, extension=roots
    )
    for factor, _ in factors:
        linear = sp.Poly(factor, unknown)
        if linear.degree() == 1:
            leading, constant = linear.all_coeffs()
            root = field.value(-constant / leading)
            if field.power(root, order) == element:
                return root
    return None


# -- units ---------------------------------------------------------------------------


def power_of_unit(power: sp.Pow) -> sp.Expr:
    """A power whose base is a positive unit `(x + y*SQRT(d))/2` of a quadratic field,
    where `x^2 - d*y^2` is 4 or -4, written over the least such unit above 1, of which
    every other is a power: `(12*SQRT(2) + 17)^n` is `(SQRT(2) + 1)^(4*n)` and `(SQRT(2) -
    1)^n` is `(SQRT(2) + 1)^(-n)`. For a positive `u`, `(u^k)^n` is `u^(k*n)` for every
    `n`."""
    base, exponent = power.args
    if not (base.is_Add and len(base.args) == 2 and is_surd_number(base)):
        return power
    rational, irrational = base.as_coeff_Add()
    coefficient, root = irrational.as_coeff_Mul()
    d, x, y = root**2, 2 * rational, 2 * coefficient
    if not (rational and d.is_Integer and x.is_Integer and y.is_Integer):
        return power
    if abs(x**2 - d * y**2) != 4 or not positivity.positive(base):
        return power
    # The solutions of least `y` for either sign, the least unit among them.
    found = [_magnitudes(pair) for n in (4, -4) for pair in diop_DN(d, n)]
    p, q = min((pair for pair in found if pair[1]), key=lambda pair: pair[::-1])
    # Of a unit, its conjugate and their negatives, the one above 1 has no minus.
    above_one = _magnitudes((x, y))
    times, reached = 1, (p, q)
    while reached[0] < above_one[0]:
        reached = (
            (reached[0] * p + d * reached[1] * q) / 2,
            (reached[0] * q + reached[1] * p) / 2,
        )
        times += 1
    if reached != above_one:
        return power
    if x < 0 or y < 0:
        times = -times
    return power if times == 1 else (p / 2 + q * root / 2) ** (times * exponent)


def _magnitudes(pair: Sequence[sp.Integer]) -> tuple[sp.Integer, sp.Integer]:
    return abs(sp.Integer(pair[0])), abs(sp.Integer(pair[1]))
