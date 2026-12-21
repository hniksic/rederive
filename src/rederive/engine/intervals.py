"""Using declared intervals beyond the sign they imply.

A sympy symbol can carry "above zero" but not "below one", so for `x :epsilon Real (0,
1)` the upper bound is lost in conversion, and `ABS(x - 1)` stays as is where Derive
answers `1 - x`.

So the bounds are kept beside the expression, as predicates for `ask`'s second
argument, and this module asks one kind of question: what sign does a subexpression
keep over the whole box the declarations describe? That settles absolute values,
`SIGN`, `MAX`/`MIN`, and `IF` tests.

How the question is asked:

* As `nonnegative` or `nonpositive` where that suffices, so closed bounds work too:
  `ABS(x - 1)` is `1 - x` over `[0, 1]` as well as `(0, 1)`, where the strict question
  would be undecided. Only `SIGN` needs the strict form, since zero is a third answer.

* Integer variables are replaced by real stand-ins. Sympy answers nothing about a
  symbol declared integer and bounded by a relation, and every integer in an interval
  is a real in it, so the relaxed question can only lose answers, never change them.
  It loses none that matter, since what integrality alone settles is settled earlier.

* Only when a bound says something the symbol can't. A zero bound is already the
  symbol's sign and an infinite one bounds nothing, so such declarations never cost
  an `ask`.

Sympy's reasoning is tried first, which handles roughly linear bounds, then interval
arithmetic, which handles powers, absolute values and monotone functions: `x^2 - 1`
and `LN(x)` are both negative over `(0, 1)`. Interval arithmetic treats each
occurrence of a variable independently, so `x - x^2` over `(0, 1)` is put in `(-1,
1)` with unknown sign. Last, the sign is asked that holds over every value the symbols'
own assumptions allow (see `positivity`), which proves among others that a polynomial
keeps its sign over the whole real line: `x^2 + x + 1` has no real root. An undecided
question leaves the expression alone.

Without any declared interval only that last question is asked: `ABS(COS(x) + 1)` is
`COS(x) + 1` for any real `x`.

Ranges also settle a `FLOOR` constant over them, an `ASIN(SIN(t))` whose angle stays on
one branch, and the cases of a conditional.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import sympy as sp
from sympy import Q
from sympy.assumptions.assume import Predicate
from sympy.core.relational import Relational

from rederive.engine.context import Context, DomainKind
from rederive.engine.positivity import signs
from rederive.engine.ranges import Range, range_of, true
from rederive.engine.to_sympy import to_sympy
from rederive.model.expr import Node

Answer = TypeVar("Answer")

__all__ = ["covering", "decided", "settled"]

#: Heads settled by knowing the sign of an argument.
_SIGNED = (sp.Abs, sp.sign, sp.Max, sp.Min)

#: Heads settled by a known range: step functions constant over it, inverses undoing
#: their function on one branch, and conditionals whose cases it decides.
_RANGED = (sp.floor, sp.ceiling, sp.asin, sp.acos, sp.atan, sp.Piecewise)

_SETTLED = _SIGNED + _RANGED


def settled(expression: sp.Basic, context: Context) -> sp.Basic:
    """`expression` with every absolute value, sign, extremum, step, inverse and
    conditional that the declared intervals settle resolved."""
    if not expression.has(*_SETTLED):
        return expression
    box = _box(expression, context) or _UNDECLARED
    try:
        return expression.replace(
            lambda e: isinstance(e, _SETTLED),
            lambda e: _resolve(e, box, context),
            simultaneous=False,
        )
    except Exception:
        return expression


def decided(test: sp.Basic, context: Context) -> bool | None:
    """Whether the declared intervals settle this relation, and which way.

    `IF(x < 1, a, b)` is `a` where `x` is declared below one, and `x < 1` alone is
    `true` there: both ask the same question.
    """
    if isinstance(test, (sp.And, sp.Or, sp.Not)):
        return _connected(test, context)
    if not isinstance(test, Relational):
        return None
    box = _box(test, context)
    if box is None:
        return _by_sign(test)
    difference = _attempt(lambda: test.lhs - test.rhs)
    if difference is None:
        return None
    for holds, predicate in _READINGS.get(type(test), ()):
        if box.asks(predicate, difference):
            return holds
    return None


def _by_sign(test: Relational) -> bool | None:
    """An ordering settled by the sign of the difference of its sides over every real
    value of its variables (see `positivity`): `4 - 3*COS(t)^2 > 0` holds, the
    difference lying in [1, 4]. None where no sign is proved."""
    readings = _READINGS.get(type(test))
    if readings is None or isinstance(test, (sp.Equality, sp.Unequality)):
        return None
    if not test.free_symbols:
        return None
    difference = _attempt(lambda: test.lhs - test.rhs)
    if difference is None or not isinstance(difference, sp.Expr):
        return None
    for holds, predicate in readings:
        if _UNDECLARED.asks(predicate, difference):
            return holds
    return None


def bounded_above(expression: sp.Basic, context: Context) -> bool:
    """Whether the declared intervals keep `expression` below some number."""
    box = _attempt(lambda: _box(expression, context)) or _UNDECLARED
    reach = box.range_of(expression)
    return reach is not None and reach.high.is_finite is True


def _connected(test: sp.Basic, context: Context) -> bool | None:
    """Decide a conjunction, disjunction or negation from its operands."""
    if isinstance(test, sp.Not):
        inner = decided(test.args[0], context)
        return None if inner is None else not inner
    conjunction = isinstance(test, sp.And)
    verdicts = [decided(operand, context) for operand in test.args]
    if (not conjunction) in verdicts:
        return not conjunction
    if all(verdict is conjunction for verdict in verdicts):
        return conjunction
    return None


def covering(symbol: sp.Symbol, context: Context) -> list[sp.Basic] | None:
    """Expressions in one positive variable that together cover every value the
    declaration allows `symbol`, or None if it declares no interval.

    This lets sympy, which only knows "positive", work over an interval: `(1, inf)` is
    `1 + p` for positive `p`, `(0, 1)` is `1/(1 + p)`, and each closed end is added as
    its own value. The variable is the positive symbol `p` in the first expression.
    """
    domain = context.domain(symbol.name)
    if domain.kind not in (DomainKind.REAL, DomainKind.UNKNOWN):
        return None
    low, high = _bound(domain.low), _bound(domain.high)
    low = None if low is None or not low.is_finite else low
    high = None if high is None or not high.is_finite else high
    if low is None and high is None:
        return None
    size = sp.Dummy("p", positive=True)
    if high is None:
        values = [low + size]
    elif low is None:
        values = [high - size]
    else:
        values = [low + (high - low) / (1 + size)]
    if low is not None and domain.closed_low:
        values.append(low)
    if high is not None and domain.closed_high:
        values.append(high)
    return values


#: Each relation as (verdict, predicate on `lhs - rhs`) pairs. The first predicate
#: that holds decides; the one for "holds" comes first since relations usually do.
_READINGS: dict[type, tuple[tuple[bool, Predicate], ...]] = {
    sp.StrictLessThan: ((True, Q.negative), (False, Q.nonnegative)),
    sp.LessThan: ((True, Q.nonpositive), (False, Q.positive)),
    sp.StrictGreaterThan: ((True, Q.positive), (False, Q.nonpositive)),
    sp.GreaterThan: ((True, Q.nonnegative), (False, Q.negative)),
    sp.Equality: ((True, Q.zero), (False, Q.nonzero)),
    sp.Unequality: ((True, Q.nonzero), (False, Q.zero)),
}


# -- the box -----------------------------------------------------------------


@dataclass(frozen=True)
class _Box:
    """The declared intervals, for asking questions against."""

    #: The conjunction of all bounds as predicates.
    facts: sp.Basic
    #: Real stand-ins for the integer variables.
    standing_in: dict[sp.Symbol, sp.Symbol]

    #: Each bounded variable's interval, including the real stand-ins.
    ranges: dict[sp.Symbol, Range]

    def asks(self, predicate: Predicate, expression: sp.Basic) -> bool:
        """Whether `predicate` holds of `expression` everywhere in the box.

        Sympy is asked first, then the interval arithmetic of `ranges`, which sees
        through absolute values and monotone functions that sympy doesn't:
        `ABS(x) < 1` over `(-1, 1)`, and `LN(x) < 0` over `(0, 1)`. Last, what holds for
        every value the variables may take (see `positivity`).
        """
        relaxed = expression.xreplace(self.standing_in)
        # Without facts `ask` knows only the symbols' assumptions, which sympy has
        # already used in building the expression.
        if self.facts is not sp.true:
            if _attempt(lambda: sp.ask(predicate(relaxed), self.facts)) is True:
                return True
        # SymPy limitation, still in 1.15.0rc3: ask doesn't decide `log(w) < 0` for `w` in
        # `(0, 1)`, `Abs(w) < 1` for `w` in `(-1, 1)`, or `w**2 + w + 1 > 0` for real `w`:
        # its inequalities are linear arithmetic. The first is
        # https://github.com/sympy/sympy/issues/29186, closed without a fix, an undecided
        # answer being no defect.
        if self.ranges:
            reach = _attempt(lambda: range_of(relaxed, self.ranges))
            if reach is not None and _holds(predicate, reach):
                return True
        return _attempt(lambda: signs(relaxed) <= _ALLOWED[predicate]) is True

    def range_of(self, expression: sp.Basic) -> Range | None:
        """The values `expression` takes over the box, or None if unknown."""
        relaxed = expression.xreplace(self.standing_in)
        return _attempt(lambda: range_of(relaxed, self.ranges))

    def sign_of(self, expression: sp.Basic) -> int | None:
        """1 if the expression can't be negative, -1 if it can't be positive, else
        None."""
        if self.asks(Q.nonnegative, expression):
            return 1
        return -1 if self.asks(Q.nonpositive, expression) else None


def _box(expression: sp.Basic, context: Context) -> _Box | None:
    """The declared intervals over this expression's variables, or None.

    None if no declaration adds anything to the symbols' assumptions, which is the
    common case and must stay cheap.
    """
    facts: list[sp.Basic] = []
    standing_in: dict[sp.Symbol, sp.Symbol] = {}
    ranges: dict[sp.Symbol, Range] = {}
    worth_asking = False
    for symbol in expression.free_symbols:
        if not isinstance(symbol, sp.Symbol):
            continue
        domain = context.domain(symbol.name)
        if domain.kind is DomainKind.COMPLEX or not domain.kind.is_scalar:
            continue
        about = symbol
        if domain.kind is DomainKind.INTEGER:
            # SymPy limitation, still in 1.15.0rc3: ask's linear arithmetic refuses a
            # symbol known to be an integer: `ask(Q.positive(m - 1), Q.gt(m, 2))` is None
            # for an integer m, though True for a real one.
            about = sp.Dummy(symbol.name, real=True)
            standing_in[symbol] = about
        low, high = _bound(domain.low), _bound(domain.high)
        ranges[about] = _declared(low, domain.closed_low, high, domain.closed_high)
        for value, closed, above in (
            (low, domain.closed_low, True),
            (high, domain.closed_high, False),
        ):
            if value is None or not value.is_finite:
                continue
            facts.append(_predicate(about, value, closed, above))
            # A zero bound is already the symbol's sign; only other bounds make
            # asking worthwhile.
            worth_asking = worth_asking or not value.is_zero
    if not (facts and worth_asking):
        return None
    return _Box(sp.And(*facts), standing_in, ranges)


def _predicate(
    about: sp.Symbol, value: sp.Basic, closed: bool, above: bool
) -> sp.Basic:
    """One end of an interval, as a predicate."""
    if above:
        return Q.ge(about, value) if closed else Q.gt(about, value)
    return Q.le(about, value) if closed else Q.lt(about, value)


#: The box of an expression none of whose variables has a declared interval. Interval
#: arithmetic still settles what is bounded by nature: `ABS(COS(x) + 1)` is `COS(x) +
#: 1` and `MAX(COS(x), 2)` is 2 for any real `x`.
_UNDECLARED = _Box(sp.true, {}, {})


def _bound(node: Node | None) -> sp.Basic | None:
    """The value of an interval bound, or None if it isn't a number.

    Converted without domains, as in the conversion layer, since a bound naming a
    declared variable would otherwise recurse.
    """
    if node is None:
        return None
    value = _attempt(lambda: to_sympy(node, Context()))
    return value if getattr(value, "is_number", False) else None


#: The signs, of -1, 0 and 1, that each predicate allows.
_ALLOWED: dict[Predicate, frozenset[int]] = {
    Q.positive: frozenset({1}),
    Q.negative: frozenset({-1}),
    Q.nonnegative: frozenset({0, 1}),
    Q.nonpositive: frozenset({-1, 0}),
    Q.nonzero: frozenset({-1, 1}),
    Q.zero: frozenset({0}),
}


def _holds(predicate: Predicate, reach: Range) -> bool:
    """Whether `predicate` holds for every value in `reach`."""
    return reach.signs <= _ALLOWED[predicate]


def _declared(
    low: sp.Basic | None, closed_low: bool, high: sp.Basic | None, closed_high: bool
) -> Range:
    """The range of a variable given its declared bounds."""
    low = sp.S.NegativeInfinity if low is None else low
    high = sp.S.Infinity if high is None else high
    return Range(
        low,
        high,
        not (closed_low and low.is_finite),
        not (closed_high and high.is_finite),
    )


# -- what a sign settles -----------------------------------------------------


def _resolve(head: sp.Basic, box: _Box, context: Context) -> sp.Basic:
    """One head, resolved using the box if possible."""
    if isinstance(head, sp.Piecewise):
        return _cases(head, context)
    if isinstance(head, (sp.floor, sp.ceiling)):
        return _step(head, box)
    if isinstance(head, (sp.asin, sp.acos, sp.atan)):
        return _inverted(head, box)
    if isinstance(head, (sp.Max, sp.Min)):
        return _extremum(head, box)
    if isinstance(head, sp.sign):
        return _signum(head, box)
    argument = head.args[0]
    sign = box.sign_of(argument)
    return head if sign is None else sign * argument


def _cases(head: sp.Piecewise, context: Context) -> sp.Basic:
    """A conditional without the cases the box rules out, or the one case it picks.

    False cases are dropped, and a true case is the answer if all before it were
    dropped: `SUM(x^k, k, 0, inf)` over `(0, 1)` is `1/(1 - x)`, and over `(1, inf)` it
    is the sum itself (the else case).
    """
    kept = []
    for value, condition in head.args:
        verdict = True if condition is sp.true else decided(condition, context)
        if verdict is False:
            continue
        if verdict is True and not kept:
            return value
        kept.append((value, condition))
        if verdict is True:
            break
    if len(kept) == len(head.args):
        return head
    if not kept:
        return sp.nan
    return sp.Piecewise(*kept)


def _step(head: sp.Basic, box: _Box) -> sp.Basic:
    """`FLOOR(u)` as the lower integer when `u` stays in `[n, n + 1)`; `CEILING`
    likewise from above."""
    if len(head.args) != 1:
        return head
    reach = box.range_of(head.args[0])
    if reach is None or not (reach.low.is_finite and reach.high.is_finite):
        return head
    if isinstance(head, sp.floor):
        whole = sp.floor(reach.low)
        above = whole + 1
        if true(reach.high < above) or (reach.high_open and reach.high == above):
            return whole
        return head
    whole = sp.ceiling(reach.high)
    below = whole - 1
    if true(reach.low > below) or (reach.low_open and reach.low == below):
        return whole
    return head


def _inverted(head: sp.Basic, box: _Box) -> sp.Basic:
    """`ASIN(SIN(t))`, `ACOS(COS(t))` or `ATAN(TAN(t))`, when `t` stays on one branch,
    as `t` mapped to the principal branch.

    `ASIN(SIN(t))` is `t` over `[-pi/2, pi/2]` and `pi - t` over `[pi/2, 3*pi/2]`; on
    branch `k` it is `(-1)^k*(t - k*pi)`. Arc cosine branches start at multiples of
    pi, and arc tangent branches are the open intervals of width pi centered on them.

    A real `t` that may be on more than one branch gets the branch as a function of
    `t` (see `_on_any_branch`), and a complex number `t` is mapped by its real part
    (see `_complex_on_one_branch`).
    """
    inner = head.args[0]
    function = {sp.asin: sp.sin, sp.acos: sp.cos, sp.atan: sp.tan}[type(head)]
    if not isinstance(inner, function):
        return head
    angle = inner.args[0]
    branched = _on_one_branch(head, angle, box)
    if branched is not head:
        return branched
    if angle.is_number and angle.is_extended_real is False:
        return _complex_on_one_branch(head, angle)
    if angle.is_extended_real is not True:
        return branched
    return _on_any_branch(head, angle, box)


def _complex_on_one_branch(head: sp.Basic, angle: sp.Basic) -> sp.Basic:
    """The inverse `head` of its function at a non-real number `angle`, or `head`.

    The branches are the vertical strips over the real branches, open at both sides:
    along a side, the function takes values on the inverse's branch cut, where the
    principal value depends on a convention. Inside a strip the real case's mapping
    holds, so `ATAN(TAN(11 + 30*#i))` is `11 - 4*pi + 30*#i`.
    """
    real = sp.re(angle)
    if not real.is_number or real.is_extended_real is not True:
        return head
    pi = sp.pi
    if isinstance(head, sp.acos):
        turns = sp.floor(real / pi)
        start, end = turns * pi, (turns + 1) * pi
    else:
        turns = sp.floor(real / pi + sp.S.Half)
        start, end = (turns - sp.S.Half) * pi, (turns + sp.S.Half) * pi
    if not (turns.is_Integer and true(real > start) and true(real < end)):
        return head
    if isinstance(head, sp.acos):
        return angle - start if turns.is_even else end - angle
    if isinstance(head, sp.atan):
        return angle - turns * pi
    return (-1) ** turns * (angle - turns * pi)


def _on_any_branch(head: sp.Basic, angle: sp.Basic, box: _Box) -> sp.Basic:
    """`ASIN(SIN(t))`, `ACOS(COS(t))` or `ATAN(TAN(t))` for any real `t`.

    With `k = FLOOR(t/pi + 1/2)`, the branch nearest `t`, `ATAN(TAN(t))` is
    `t - k*pi` and `ASIN(SIN(t))` is `(-1)^k*(t - k*pi)`, while `ACOS(COS(t))` is
    `ABS(t - 2*pi*FLOOR(t/(2*pi) + 1/2))`. Each holds for every real `t` (where
    `TAN(t)` is defined), including the ends of the branches. A floor the box settles
    is settled here: `ACOS(COS(x))` over `(-1, 1)` is `ABS(x)`.
    """
    pi = sp.pi
    if isinstance(head, sp.acos):
        turns = _step(sp.floor(angle / (2 * pi) + sp.S.Half), box)
        return sp.Abs(angle - 2 * pi * turns)
    turns = _step(sp.floor(angle / pi + sp.S.Half), box)
    reduced = angle - turns * pi
    return reduced if isinstance(head, sp.atan) else sp.S.NegativeOne**turns * reduced


def _on_one_branch(head: sp.Basic, angle: sp.Basic, box: _Box) -> sp.Basic:
    """The inverse `head` of its function at `angle`, where the box keeps `angle` on
    one branch, or `head` itself."""
    reach = box.range_of(angle)
    if reach is None or not (reach.low.is_finite and reach.high.is_finite):
        return head
    pi = sp.pi
    if isinstance(head, sp.acos):
        turns = sp.floor(reach.low / pi)
        start, end = turns * pi, (turns + 1) * pi
        if not (true(reach.low >= start) and true(reach.high <= end)):
            return head
        return angle - start if turns.is_even else end - angle
    turns = sp.floor(reach.low / pi + sp.S.Half)
    start, end = (turns - sp.S.Half) * pi, (turns + sp.S.Half) * pi
    if isinstance(head, sp.atan):
        after = true(reach.low > start) or (reach.low_open and reach.low == start)
        before = true(reach.high < end) or (reach.high_open and reach.high == end)
        inside = after and before
        return angle - turns * pi if inside else head
    if not (true(reach.low >= start) and true(reach.high <= end)):
        return head
    return (-1) ** turns * (angle - turns * pi)


def _signum(head: sp.Basic, box: _Box) -> sp.Basic:
    """`SIGN(u)`, using strict questions since zero is a separate answer."""
    argument = head.args[0]
    if box.asks(Q.positive, argument):
        return sp.S.One
    if box.asks(Q.negative, argument):
        return sp.S.NegativeOne
    return head


def _extremum(head: sp.Basic, box: _Box) -> sp.Basic:
    """`MAX(a, b)` or `MIN(a, b)`, if the box decides which argument it is.

    Only two arguments are handled; more would need pairwise comparisons, and
    nothing in the corpus uses them.
    """
    if len(head.args) != 2:
        return head
    left, right = head.args
    sign = box.sign_of(left - right)
    if sign is None:
        return head
    larger = isinstance(head, sp.Max)
    return left if (sign > 0) == larger else right


def _attempt(question: Callable[[], Answer]) -> Answer | None:
    """The answer, or None if the question raised."""
    try:
        return question()
    except Exception:
        return None
