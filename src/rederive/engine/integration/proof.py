"""Proofs that an answer to an integral is correct.

No sympy answer is trusted. An antiderivative is kept only if its derivative is proved
equal to the integrand, and its endpoint difference is taken as a definite integral
only if it is proved continuous between the endpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import sympy as sp
from sympy.functions.elementary.trigonometric import TrigonometricFunction

from rederive.engine.branches import RealPower
from rederive.engine.fresh import forgotten
from rederive.engine.integration.waves import waving, zeros_between, zeros_in_a_period
from rederive.engine.rewriting import Rewrite, attempt, rationalized

__all__ = [
    "Stretch",
    "agrees",
    "agrees_at",
    "breaks_in_waves",
    "differentiates_back",
    "holds",
    "positive_where_defined",
    "proved_zero",
    "unbroken",
]


def positive_where_defined(value: sp.Basic, integrand: sp.Basic) -> bool:
    """Whether `value` is positive for every value of its variables at which the
    integrand is defined.

    A real variable at which zero leaves the integrand undefined, as `s` in
    `#e^(-x^2/(2*s^2))`, is taken to be nonzero, so `1/(2*s^2)` is positive.
    """
    if value.is_positive:
        return True
    # A division by zero in an inactive branch excludes no value.
    if integrand.has(sp.Piecewise):
        return False
    stand_ins = {}
    for symbol in value.free_symbols:
        if not symbol.is_real:
            continue
        at_zero = attempt(integrand, lambda f: f.subs(symbol, 0))
        if at_zero is not None and at_zero.has(sp.zoo, sp.nan):
            stand_ins[symbol] = sp.Dummy(symbol.name, real=True, nonzero=True)
    if not stand_ins:
        return False
    written = attempt(value, lambda v: v.xreplace(stand_ins))
    return written is not None and written.is_positive is True


def unbroken(
    expression: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> bool:
    """Whether the expression is proved continuous in the variable on the open interval
    from `low` to `high`, off every branch cut, for every real parameter value at which
    it is defined.

    This is what makes an antiderivative's endpoint difference equal the integral. A
    jump (a logarithm whose argument crosses zero) makes the difference miss it. A
    logarithm or power of an argument negative throughout stays on one side of its cut,
    so it counts as continuous; `POLYLOG(s, z)`, whose cut is past 1, is taken only for
    `z` below 1.

    The proof follows the expression's structure, as described in `Stretch`.
    """
    span = attempt(high, lambda h: h - low)
    if span is None or span.is_extended_positive is not True:
        return False
    return Stretch(variable, low, high).continuous(expression)


class Stretch:
    """An open interval of a real variable, and proofs about expressions over it.

    An expression is continuous if it is a constant, the variable, or a sum, product or
    function of continuous expressions such that:

    - a power with a constant exponent has a nonzero base, a nonnegative integer
      exponent, or a positive exponent and a real base;
    - a power with the variable in its exponent has a positive base, or a nonzero
      constant one;
    - entire functions (`ENTIRE`, and the absolute value) take any argument; `REAL`
      functions a real one; the quotients in `QUOTIENTS` a real one off the poles;
    - `NONZERO` functions take a real nonzero argument; the cosine integrals and the
      logarithmic integral a positive one (the latter not 1);
    - the arcsine and arccosine take an argument in [-1, 1], the inverse hyperbolic
      cosine one at least 1, the inverse hyperbolic tangent and cotangent one inside
      and outside (-1, 1), and `POLYLOG(s, z)` a real `z` below 1.

    An expression is real if built from real constants, the variable, and these
    functions at real arguments, with roots of nonnegative and logarithms of positive
    arguments.

    Signs are decided by sympy's assumptions, with the variable written as an endpoint
    plus or minus a positive offset `p`, or as the point `p/(1 + p)` of the way along.
    Failing that, a parameter-free argument is decided by `solveset` on the interval
    and its sign at the middle, or between its zeros if it has waves in it.
    """

    #: The functions continuous for any continuous argument.
    ENTIRE = (
        sp.exp, sp.sin, sp.cos, sp.sinh, sp.cosh, sp.erf, sp.erfc, sp.erfi, sp.Si,
        sp.Shi, sp.fresnels, sp.fresnelc,
    )
    #: The functions continuous and real for a continuous real argument.
    REAL = (sp.atan, sp.asinh, sp.tanh)
    #: The quotients, each mapped to the function whose zeros are its poles.
    QUOTIENTS = {sp.tan: sp.cos, sp.sec: sp.cos, sp.cot: sp.sin, sp.csc: sp.sin}
    #: The functions continuous for a continuous real argument that is not zero.
    NONZERO = (sp.log, sp.Ei, sp.sign, sp.acot, sp.coth)

    def __init__(self, variable: sp.Basic, low: sp.Basic, high: sp.Basic):
        self.variable, self.low, self.high = variable, low, high
        offset = sp.Dummy("p", positive=True)
        self.covers = []
        if low.is_finite and high.is_finite:
            self.covers.append(low + (high - low) * offset / (1 + offset))
        if low.is_finite:
            self.covers.append(low + offset)
        if high.is_finite:
            self.covers.append(high - offset)
        if not self.covers:
            self.covers.append(sp.Dummy("r", real=True))
        if low.is_finite and high.is_finite:
            self.middle = (low + high) / 2
        elif low.is_finite:
            self.middle = low + 1
        elif high.is_finite:
            self.middle = high - 1
        else:
            self.middle = sp.S.Zero
        self.known: dict[tuple[str, sp.Basic], bool] = {}

    def _remembered(self, kind: str, expression: sp.Basic, decide) -> bool:
        key = (kind, expression)
        if key not in self.known:
            self.known[key] = False
            self.known[key] = bool(decide(expression))
        return self.known[key]

    def continuous(self, expression: sp.Basic) -> bool:
        return self._remembered("continuous", expression, self._continuous)

    def real(self, expression: sp.Basic) -> bool:
        return self._remembered("real", expression, self._real)

    def positive(self, expression: sp.Basic) -> bool:
        return self._remembered("positive", expression, self._positive)

    def nonnegative(self, expression: sp.Basic) -> bool:
        return self._remembered("nonnegative", expression, self._nonnegative)

    def nonzero(self, expression: sp.Basic) -> bool:
        return self._remembered("nonzero", expression, self._nonzero)

    def imaginary(self, expression: sp.Basic) -> bool:
        return self._remembered("imaginary", expression, self._imaginary)

    def _continuous(self, expression: sp.Basic) -> bool:
        if not expression.has(self.variable) or expression == self.variable:
            return True
        if isinstance(expression, (sp.Add, sp.Mul)):
            return all(self.continuous(term) for term in expression.args)
        if isinstance(expression, (sp.Pow, RealPower)):
            base, exponent = expression.args
            # Odd powers are continuous along the real axis for
            # fixed exponent. Varying the exponent above a negative
            # operand can change sheet arbitrarily close to a point.
            if isinstance(expression, RealPower) and (
                exponent.has(self.variable) or not self.real(base)
            ):
                return False
            if not self.continuous(base):
                return False
            if exponent.has(self.variable):
                if not self.continuous(exponent):
                    return False
                if base.has(self.variable):
                    return self.positive(base)
                return base.is_zero is False
            if exponent.is_integer and exponent.is_nonnegative:
                return True
            if exponent.is_integer:
                return self.nonzero(base)
            if self.real(exponent) and self.imaginary(base):
                # Off the negative real axis, where the cut is, unless zero.
                return self.nonzero(base)
            if not (self.real(base) and self.real(exponent)):
                return False
            return exponent.is_positive is True or self.nonzero(base)
        if not isinstance(expression, sp.Function):
            return False
        arguments = expression.args
        if isinstance(expression, sp.polylog):
            order, argument = arguments
            return (
                not order.has(self.variable)
                and self.continuous(argument)
                and self.real(argument)
                and self.positive(1 - argument)
            )
        if len(arguments) != 1:
            return False
        (argument,) = arguments
        if not self.continuous(argument):
            return False
        if isinstance(expression, self.ENTIRE + (sp.Abs,)):
            return True
        if not self.real(argument):
            return self.imaginary(argument) and self._imaginary_kernel(
                expression, argument
            )
        if isinstance(expression, self.REAL):
            return True
        for quotient, denominator in self.QUOTIENTS.items():
            if isinstance(expression, quotient):
                return self.nonzero(denominator(argument))
        if isinstance(expression, self.NONZERO):
            return self.nonzero(argument)
        return self._real_kernel(expression, argument)

    def _real_kernel(self, expression: sp.Basic, argument: sp.Basic) -> bool:
        """Whether a function that is real on only part of the real line is continuous and
        real at this argument.
        """
        if isinstance(expression, (sp.asin, sp.acos)):
            return self.nonnegative(1 - argument**2)
        if isinstance(expression, sp.acosh):
            return self.nonnegative(argument - 1)
        if isinstance(expression, sp.atanh):
            return self.positive(1 - argument**2)
        if isinstance(expression, sp.acoth):
            return self.positive(argument**2 - 1)
        if isinstance(expression, (sp.Ci, sp.Chi)):
            return self.positive(argument)
        if isinstance(expression, sp.li):
            return self.positive(argument) and self.nonzero(argument - 1)
        return False

    def _imaginary_kernel(self, expression: sp.Basic, argument: sp.Basic) -> bool:
        """Whether a function is continuous at an imaginary argument `#i*w`, `w` real
        and continuous: each branch cut on the imaginary axis is avoided. So
        `ATAN(SQRT(t)/SQRT(1 - t))`, an antiderivative's term, is continuous for
        negative `t`, where its argument is `#i*w` with `ABS(w) < 1`."""
        if isinstance(expression, (sp.atan, sp.asinh)):
            # Cuts where |w| >= 1; `1 + argument^2` is `1 - w^2`.
            return self.positive(1 + argument**2)
        if isinstance(expression, (sp.asin, sp.acos, sp.atanh)):
            return True
        if isinstance(expression, (sp.log, sp.acosh, sp.acot, sp.acoth)):
            return self.nonzero(argument)
        return False

    def _imaginary(self, expression: sp.Basic) -> bool:
        """Whether the expression is `#i` times a real one: an imaginary constant, a
        product with an odd number of imaginary factors and the others real, or a
        half-odd power of a base negative throughout."""
        if not expression.has(self.variable):
            return expression.is_imaginary is True or (
                expression.is_zero is False
                and attempt(expression, lambda e: sp.S((e / sp.I).is_extended_real))
                is sp.true
            )
        if isinstance(expression, sp.Add):
            return all(self.imaginary(term) for term in expression.args)
        if isinstance(expression, sp.Mul):
            return self._mixed(expression.args) == 1
        if isinstance(expression, sp.Pow):
            base, exponent = expression.args
            return (
                exponent.is_Rational is True
                and exponent.q == 2
                and self.real(base)
                and self.positive(-base)
            )
        return False

    def _mixed(self, factors: tuple[sp.Basic, ...]) -> int | None:
        """The parity of the number of imaginary factors when every factor is real or
        imaginary, else None."""
        count = 0
        for factor in factors:
            if self.real(factor):
                continue
            if not self.imaginary(factor):
                return None
            count += 1
        return count % 2

    def _real(self, expression: sp.Basic) -> bool:
        if expression == self.variable:
            return True
        if not isinstance(expression, (sp.Add, sp.Mul, sp.Pow, sp.Function)):
            return expression.is_extended_real is True
        if isinstance(expression, sp.Mul):
            if all(self.real(term) for term in expression.args):
                return True
            return self._mixed(expression.args) == 0
        if isinstance(expression, sp.Add):
            return all(self.real(term) for term in expression.args)
        if isinstance(expression, sp.Pow):
            base, exponent = expression.args
            if not (self.real(base) and self.real(exponent)):
                return False
            return exponent.is_integer is True or self.nonnegative(base)
        if isinstance(expression, sp.polylog):
            order, argument = expression.args
            return self.real(order) and self.real(argument) and self.positive(
                1 - argument
            )
        if len(expression.args) != 1 or not self.real(expression.args[0]):
            return False
        argument = expression.args[0]
        if isinstance(expression, sp.log):
            return self.positive(argument)
        if isinstance(
            expression,
            self.ENTIRE + self.REAL + tuple(self.QUOTIENTS) + (sp.Abs, sp.sign),
        ) or isinstance(expression, (sp.Ei, sp.acot, sp.coth)):
            return True
        return self._real_kernel(expression, argument)

    def _assumed(self, expression: sp.Basic, ask: Callable[[sp.Basic], bool]) -> bool:
        """Whether sympy's assumptions answer yes over one of the interval's covers."""
        if not expression.has(self.variable):
            return bool(attempt(expression, lambda e: sp.S(ask(e) is True)))
        for cover in self.covers:
            written = attempt(expression, lambda e: e.subs(self.variable, cover))
            if written is None:
                continue
            for form in (written, attempt(written, sp.together)):
                if form is not None and attempt(form, lambda e: sp.S(ask(e) is True)):
                    return True
        return False

    def _nowhere(self, relation: sp.Basic) -> bool:
        """Whether `solveset` finds that a relation in the variable alone, without waves
        in it, holds nowhere on the interval."""
        if relation.free_symbols != {self.variable}:
            return False
        inside = sp.Interval.open(self.low, self.high)
        found = attempt(relation, lambda r: sp.solveset(r, self.variable, inside))
        return found is not None and found.is_empty is True

    def _signs(self, expression: sp.Basic) -> list[sp.Basic] | None:
        """The values of a continuous real function with waves in it, one between each two
        of its zeros, which have every sign it takes on the interval off its zeros,
        followed by 0 if it has a zero; None if its zeros aren't found.

        `solveset` misses zeros of waves, so they are those of `integration.waves`, over a
        period unless both ends are numbers.
        """
        variable, low, high = self.variable, self.low, self.high
        if low.is_number and high.is_number and low.is_finite and high.is_finite:
            zeros = zeros_between(expression, variable, low, high)
        else:
            found = zeros_in_a_period(expression, variable)
            if found is None:
                return None
            period, zeros = found
            low, high = (zeros[-1] - period, zeros[-1]) if zeros else (sp.S.Zero, period)
        if zeros is None:
            return None
        points = [low, *zeros, high]
        values = [
            attempt(expression, lambda e: e.subs(variable, (left + right) / 2))
            for left, right in zip(points, points[1:])
            if left != right
        ]
        if None in values:
            return None
        return [*values, sp.S.Zero] if zeros else values

    def _plain(self, expression: sp.Basic) -> bool:
        """Whether the expression is a continuous real function of the variable alone."""
        return (
            expression.free_symbols == {self.variable}
            and self.continuous(expression)
            and self.real(expression)
        )

    def _positive(self, expression: sp.Basic) -> bool:
        if self._assumed(expression, lambda e: e.is_positive):
            return True
        if not self._plain(expression):
            return False
        if waving(expression, self.variable):
            signs = self._signs(expression)
            return signs is not None and all(value.is_positive for value in signs)
        if not self._nowhere(sp.Eq(expression, 0)):
            return False
        at_middle = attempt(expression, lambda e: e.subs(self.variable, self.middle))
        return at_middle is not None and at_middle.is_positive is True

    def _nonnegative(self, expression: sp.Basic) -> bool:
        if self._assumed(expression, lambda e: e.is_nonnegative):
            return True
        if not self._plain(expression):
            return False
        if waving(expression, self.variable):
            signs = self._signs(expression)
            return signs is not None and all(value.is_nonnegative for value in signs)
        return self._nowhere(sp.Lt(expression, 0))

    def _nonzero(self, expression: sp.Basic) -> bool:
        if self._assumed(expression, lambda e: e.is_zero is False):
            return True
        if isinstance(expression, sp.Mul):
            return all(self.nonzero(factor) for factor in expression.args)
        if isinstance(expression, sp.Pow) and not expression.exp.has(self.variable):
            return self.nonzero(expression.base)
        if isinstance(expression, sp.exp):
            return True
        conjugate = self._conjugate(expression)
        if conjugate is not None and self.continuous(expression):
            product = attempt(expression * conjugate, sp.expand)
            if product is not None and self.nonzero(product):
                return True
        if not self._plain(expression):
            return False
        if waving(expression, self.variable):
            signs = self._signs(expression)
            return signs is not None and len(signs) == 1
        return self._nowhere(sp.Eq(expression, 0))

    def _conjugate(self, expression: sp.Basic) -> sp.Basic | None:
        """The sum with the sign of its single square-root term flipped, or None.

        Since `(p + c*SQRT(R))*(p - c*SQRT(R)) = p^2 - c^2*R`, the sum is nonzero
        wherever that product is and the sum is continuous.
        """
        if not isinstance(expression, sp.Add):
            return None
        rooted = [
            term
            for term in expression.args
            if any(
                power.exp == sp.S.Half and power.base.has(self.variable)
                for power in term.atoms(sp.Pow)
            )
        ]
        if len(rooted) != 1:
            return None
        return expression - 2 * rooted[0]


#: Steps that jump as often as their argument grows by 1.
_ROUNDING = (sp.floor, sp.ceiling, sp.frac)


def breaks_in_waves(
    expression: sp.Basic,
    variable: sp.Basic,
    low: sp.Basic,
    high: sp.Basic,
    roots: bool,
) -> bool:
    """Whether the expression may break again and again in the variable between `low` and
    `high`: it has a floor of it, or a function with a break whose argument has a wave or
    a floor in it, and isn't proved to stay off the break.

    The sign of a wave breaks where the wave is zero, and an arctangent where its argument
    has a pole; an arcsine has a kink where its argument is 1 or -1. Functions of
    anything else, such as the sign of a polynomial, an exponential or a logarithm, have
    finitely many zeros. Roots and logarithms of waves count only if `roots`.
    """

    def waving(part: sp.Basic) -> bool:
        return any(
            call.has(variable) and (not isinstance(call, sp.exp) or call.has(sp.I))
            for call in part.atoms(TrigonometricFunction, sp.exp, *_ROUNDING)
        )

    if not waving(expression):
        return False
    stretch = Stretch(variable, low, high)

    def steady(part: sp.Basic) -> bool:
        """Whether a function with a break, of a waving argument, stays off it, at the
        finite ends too: sympy takes a value there from either side of a break."""
        if len(part.args) > 1 and not isinstance(part, (sp.Heaviside, sp.Pow)):
            return False
        argument = part.args[0]
        at_ends = [
            attempt(argument, lambda a: sp.limit(a, variable, end, side))
            for end, side in ((low, "+"), (high, "-"))
            if not end.is_infinite
        ]
        if not stretch.continuous(argument) or not all(
            at_end is not None and at_end.is_finite for at_end in at_ends
        ):
            return False
        if isinstance(part, (sp.sign, sp.Abs, sp.Heaviside)):
            off = stretch.nonzero(argument)
            return off and all(at_end.is_zero is False for at_end in at_ends)
        if isinstance(part, (sp.atan, sp.acot)):
            return stretch.continuous(part) and (
                isinstance(part, sp.atan)
                or all(at_end.is_zero is False for at_end in at_ends)
            )
        if isinstance(part, (sp.asin, sp.acos)):
            room = 1 - argument**2
            return stretch.positive(room) and all(
                (1 - at_end**2).is_positive for at_end in at_ends
            )
        if isinstance(part, (sp.Pow, sp.log)):
            return stretch.positive(argument) and all(
                at_end.is_positive for at_end in at_ends
            )
        return False

    broken = (
        sp.sign, sp.Abs, sp.Heaviside, sp.Max, sp.Min, sp.Piecewise, sp.arg,
        sp.atan, sp.acot, sp.asin, sp.acos, sp.asec, sp.acsc, sp.atan2,
    )
    for part in expression.atoms(*_ROUNDING):
        if part.has(variable):
            return True
    parts = expression.atoms(*broken)
    if roots:
        parts |= expression.atoms(sp.log)
        parts |= {
            power
            for power in expression.atoms(sp.Pow)
            if power.exp.is_integer is not True and power.base.has(variable)
        }
    return any(
        waving(part) and not steady(part)
        for part in sorted(parts, key=sp.default_sort_key)
    )


def agrees(candidate: sp.Basic, answer: sp.Basic) -> bool:
    """Whether a candidate is the answer, decided rather than merely not refuted."""
    if candidate.has(sp.nan, sp.zoo):
        return False
    if answer is sp.nan or answer.is_infinite or candidate.is_infinite:
        return candidate == answer
    difference = attempt(candidate, lambda c: sp.simplify(c - answer))
    return difference == 0


def agrees_at(
    candidate: sp.Basic, parameter: sp.Basic, point: sp.Basic, answer: sp.Basic
) -> bool:
    """Whether a candidate is the answer at a point, or tends to it there from both
    sides where the answer is infinite and the candidate has a pole there."""
    value = attempt(candidate, lambda c: c.subs(parameter, point))
    if value is not None and agrees(value, answer):
        return True
    if answer is sp.nan or not answer.is_infinite:
        return False
    return all(
        attempt(candidate, lambda c: sp.limit(c, parameter, point, side)) == answer
        for side in ("+", "-")
    )


# SymPy issue, partly fixed in 1.15.0rc3: SymPy's antiderivatives can be wrong, so each is
# proved. Still in 1.15.0rc3: for real `x` the Meijer G route's
# `integrate(sin(x)/x**2, x)` is wrong for `x < 0`, and for `x > 0`,
# `integrate(log(x)/(x + 1), x)` is `I*pi*log(x + 1) - polylog(2, x + 1)`, whose
# derivative is off by `2*I*pi/(x + 1)`. Fixed in 1.15.0rc3: Risch gives 0 for
# `integrate(1/(x**2 + a), x)` with real `a`. The Risch case is
# https://github.com/sympy/sympy/issues/28596, fixed by PR 28189; the polylog one is
# https://github.com/sympy/sympy/issues/13850.
def differentiates_back(
    value: sp.Basic, integrand: sp.Basic, variable: sp.Basic
) -> bool:
    """Whether the answer is proved an antiderivative of the integrand, checking each
    piecewise case where it applies.

    Sympy's Risch answers `INT(1/(x^2 + a), x)` with zero for real `a`, and its Meijer
    G route gets `INT(SIN(x)/x^2, x)` wrong for negative `x`, so nothing is trusted.

    A case applies where its condition holds and earlier ones don't. If that pins a
    parameter (`a = 0` after a case for `a /= 0`), the case is proved at that value. If
    it pins the variable to isolated points, or the integrand is undefined at the
    pinned values (`COT(a*x)` at `a = 0`), nothing needs proving. Every other case must
    hold unconditionally.
    """
    if not integrand.has(variable) and value == integrand * variable:
        # A constant integrand, which may be an interval, for which the proof by
        # difference fails: an interval minus itself is not zero (`[-1, 1] - [-1, 1]`
        # is `[-2, 2]`).
        return True
    folded = attempt(value, sp.piecewise_fold)
    if folded is None:
        return False
    if not isinstance(folded, sp.Piecewise):
        return holds(folded, integrand, variable)
    earlier: list[sp.Basic] = []
    for case, condition in folded.args:
        where = attempt(
            sp.And(condition, *(sp.Not(before) for before in earlier)), sp.to_dnf
        )
        earlier.append(condition)
        if where is None:
            return False
        regions = where.args if isinstance(where, sp.Or) else (where,)
        for region in regions if where is not sp.false else ():
            if not _holds_in(region, case, integrand, variable):
                return False
    return True


def _holds_in(
    region: sp.Basic, case: sp.Basic, integrand: sp.Basic, variable: sp.Basic
) -> bool:
    """Whether a case is proved an antiderivative where a conjunction of conditions holds;
    see `differentiates_back`.

    An equation pins a parameter if it involves only that parameter (`LN(a) = 0` pins
    `a` to 1) or equates it to something free of it. With several solutions, each is
    proved. Equations that pin nothing are ignored.
    """
    conditions = region.args if isinstance(region, sp.And) else (region,)
    if any(isinstance(c, sp.Eq) and c.has(variable) for c in conditions):
        return True
    choices: list[dict[sp.Basic, sp.Basic]] = [{}]
    for condition in conditions:
        if not isinstance(condition, sp.Eq):
            continue
        widened = []
        for pinned in choices:
            values = _pins(attempt(condition, lambda c: c.subs(pinned)), variable)
            if values is None:
                widened.append(pinned)
                continue
            widened.extend({**pinned, **value} for value in values)
        choices = widened
    for pinned in choices:
        if not pinned:
            if not holds(case, integrand, variable):
                return False
            continue
        if any(
            attempt(condition, lambda c: c.subs(pinned)) is sp.false
            for condition in conditions
        ):
            continue
        there = attempt(integrand, lambda f: f.subs(pinned))
        written = attempt(case, lambda c: c.subs(pinned))
        if there is None or written is None:
            return False
        if there.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            continue
        if not holds(written, there, variable):
            return False
    return True


def _pins(
    equation: sp.Basic | None, variable: sp.Basic
) -> list[dict[sp.Basic, sp.Basic]] | None:
    """All values an equation pins one of the parameters to, or None if it pins none;
    see `_holds_in`."""
    if equation is sp.true or not isinstance(equation, sp.Eq):
        return [] if equation is sp.false else None
    left, right = equation.args
    for symbol, other in ((left, right), (right, left)):
        if isinstance(symbol, sp.Symbol) and not other.has(symbol):
            return [{symbol: other}]
    symbols = equation.free_symbols - {variable}
    if len(symbols) != 1:
        return None
    (symbol,) = symbols
    try:
        found = sp.solve(left - right, symbol, dict=True)
    except Exception:
        return None
    return found or None


# The same case can occur in several regions of a Piecewise, then again
# when picking a single formula or comparing two methods' answers.
@lru_cache(maxsize=256)
def holds(case: sp.Basic, integrand: sp.Basic, variable: sp.Basic) -> bool:
    """Whether this unconditional case's derivative is proved equal to the integrand."""
    if case.has(sp.Piecewise):
        return False
    difference = attempt(case, lambda c: sp.diff(c, variable) - integrand)
    return difference is not None and proved_zero(difference)


forgotten(holds.cache_clear)


#: Size limit, in operations, for a difference passed to `sympy.simplify` after the
#: cheap steps fail.
_SIMPLIFIED_OPERATIONS = 400


@lru_cache(maxsize=32)
def _cancelled(expression: sp.Basic) -> sp.Basic:
    """Only the numerator needs to vanish on the domain of the difference.

    Computing its gcd with the denominator can be much more expensive
    than checking the identity, especially over the Gaussian rationals.
    """
    top, _ = sp.fraction(sp.together(expression))
    return sp.cancel(top)


forgotten(_cancelled.cache_clear)


#: Cheap exact steps tried before `sympy.simplify`: put over a common denominator,
#: plain and after expanding special functions, rewriting trigonometric and hyperbolic
#: functions as exponentials, or rationalizing denominators.
_ZERO_STEPS: tuple[Rewrite, ...] = (
    _cancelled,
    lambda d: _cancelled(sp.expand_func(d)),
    lambda d: _cancelled(d.rewrite(sp.exp)),
    lambda d: _cancelled(rationalized(sp.together(d))),
)


def proved_zero(difference: sp.Basic) -> bool:
    """Whether the difference is proved zero by exact rewriting alone.

    The cheap `_ZERO_STEPS` settle most cases. `sympy.simplify` is the last resort,
    used only on small differences because its cost grows fast. Numeric evaluation is
    never used as evidence.
    """
    if difference == 0:
        return True
    if any(attempt(difference, step) == 0 for step in _ZERO_STEPS):
        return True
    try:
        if sp.count_ops(difference) > _SIMPLIFIED_OPERATIONS:
            return False
    except Exception:
        return False
    simplified = attempt(difference, sp.simplify)
    if simplified is None or simplified == difference:
        return False
    return simplified == 0 or any(
        attempt(simplified, step) == 0 for step in _ZERO_STEPS
    )
