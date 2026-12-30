"""The mathematics of soLve: finding the solutions of an equation.

This sits below the pipeline, like `factoring`, so the `solve` command and the solving
functions share it (`solution_forms` writes their answers). The result is a tuple of
entries, one worksheet line each: a relation with the variable on the left, a system's
solution vector, a chained range `-2 < x < 2`, one entry per piece of a union, or a
condition on the parameters under which every value is a solution (`R = 0`).

Three non-solutions are distinguished. The empty tuple means "no solutions found". An
identity gives `x = @1`, with the counter from `Context.arbitrary_index` so constants
are unique per session. An unsolvable equation gives itself, rearranged as the original
does (`_rearranged`); this module never raises on parser output.

`numeric_roots` is `NSOLVE`'s search, also the last resort of Mixed and Approximate
precision.

A periodic equation gets its families of solutions, each written with an arbitrary
integer `@n1`, which the alternatives of one answer share: `SIN(x) = 0` is `x = pi*@n1`
and `SIN(x) = a` is `x = ASIN(a) + 2*pi*@n1 OR x = pi - ASIN(a) + 2*pi*@n1`
(`_families_written`). So does an equation that Lambert W solves, with the integer as
the branch of W, a family for each root of a power, after the real members of the
families, which approX gives as numbers: `x*#e^x = 1` is `x = LAMBERTW(1) OR x =
LAMBERTW(1, @n1)` (`_lambert`). The counter of these integers is apart from that of
`@1`, and works the same way (`Context.integer_index`, `one_answer`). Where a family
can't be stated exactly, the answer is a finite sample near the origin instead, as
Derive gives for every periodic equation: three members of the solutions of each
equation in a SIN, COS, TAN or exponential, as Derive lists them (`_sample`), and one
member of any other family. A periodic inequality without bounds is left as it is.
The entries come in the order of `SOLUTIONS` (`_ordered`): reals ascending, then
complex ones by their real part, then symbolic ones, a family where its offset goes,
and one with no offset, as Lambert W's, after the symbolic ones. Solved `within`
bounds, a family gives every member in them instead, a periodic inequality every
range, and relations that must all hold the solutions common to them there.

Domains don't filter solutions (manual 5.4); solutions are found over the complexes,
except that an equation in the `ABS` of a real variable is solved over the reals.
`SOLVE(u, x, Real)` drops solutions known to have an imaginary component (manual 6.1),
and writes one that is real for some values of the parameters only under the exact
condition that it is: `x^2 = a` gives `x = IF(a >= 0, SQRT(a))` (`_real_where`). Where
that condition can't be stated exactly the solution stays as it is, and so do ranges
and residual equations.
"""

from __future__ import annotations

import cmath
import functools
import itertools
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction

import mpmath
import sympy as sp
from sympy.core.cache import cacheit
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.logic.boolalg import Boolean, BooleanAtom
from sympy.polys import polyroots
from sympy.simplify.fu import TR2

from rederive.engine import cubics, factored, positivity, reach, trigonometry
from rederive.engine.approximation import GUARD, simplest_rational
from rederive.engine.branches import RealPower
from rederive.engine.context import Branch, Context, DomainKind, Precision
from rederive.engine.enclosure import bounds, proved_ceiling, proved_floor, proved_sign
from rederive.engine.fresh import forgotten
from rederive.engine.generators import common_factors, rational_content
from rederive.engine.inversion import inverted
from rederive.engine.matrix_factoring import Samples, somewhere_nonzero, vanishes
from rederive.engine.ordering import main_order
from rederive.engine.printer import is_written, spelling, term_order
from rederive.engine.rewriting import bounded
from rederive.engine.scalars import scalar_form
from rederive.engine.scopes import SYMBOL_TYPES, replaceable
from rederive.engine.signs import polar_logarithms
from rederive.engine.to_sympy import (
    within_an_octant,
    UNIT_CIRCLE,
    Assign,
    Converter,
    FunDef,
    InOrder,
    InOrderOr,
    Modulo,
    PlusMinus,
    Vector,
    arc_off_the_line,
    arctangent,
    conjuncts_of,
    disjuncts_of,
)
from rederive.syntax.names import INTEGER_PREFIX, is_arbitrary_integer

__all__ = [
    "Outcome",
    "Within",
    "absorbed_points",
    "arbitrary",
    "between",
    "confined",
    "crowding",
    "equations_of",
    "family_written",
    "listed_in_order",
    "merged_ranges",
    "merged_values",
    "numeric_roots",
    "one_answer",
    "oriented",
    "outcome",
    "parameter_conditions",
    "parameter_values",
    "periodic",
    "solved_range",
    "solutions",
    "solution_variables",
    "under_conditions",
    "unsolved_equation",
    "within",
]

#: The number of pieces a bracketing scan cuts an interval into before bisecting:
#: fine enough to separate roots in ordinary worksheets, coarse enough to be cheap.
_SCAN = 64

#: How many times a piece of the scan next to a point where the equation is undefined is
#: scanned again, more finely, for a root beside that point.
_RESCANS = 2

#: How many times the piece at an end of the interval where the equation is undefined is
#: scanned again: a root can lie next to an end that is a pole or a removable
#: singularity, as a bond's yield next to a rate of zero, and scanning one piece costs
#: little.
_EDGE_RESCANS = 8

#: The starting half-width of Mixed mode's search, and the limit on doubling before
#: it gives up and returns the residual equation. The manual documents the doubling
#: but not a cap; the cap is ours, since an endless search is not an answer.
_REACH = 10
_REACH_CAP = 1 << 16


class _Constants:
    """The `@k` counter, handed out in order and never reused. In `minting`, it also
    keeps the command's counter of arbitrary integers `@nk` (see `_Answer`)."""

    def __init__(self, first: int = 1, integer: int = 1) -> None:
        self.next = max(1, first)
        self.minted: list[sp.Symbol] = []
        self.next_integer = max(1, integer)

    def fresh(self) -> sp.Symbol:
        constant = sp.Symbol(f"@{self.next}")
        self.next += 1
        self.minted.append(constant)
        return constant


#: The `@k` counter of the command being computed, or None outside `minting`.
_MINTING: ContextVar[_Constants | None] = ContextVar("minting", default=None)


@contextmanager
def minting(context: Context) -> Iterator[None]:
    """Run a command whose solves share one `@k` counter, starting at the context's.

    Every solve during the command starts past the values the earlier ones handed out,
    so `VECTOR(SOLVE(w = w, w), i, 1, 3)` gives `@1`, `@2` and `@3` rather than one
    constant three times: a utility file makes fresh unknowns this way. A command run
    inside another, as Simplify runs inside soLve, shares the outer one's counter.
    """
    if _MINTING.get() is not None:
        yield
        return
    token = _MINTING.set(_Constants(context.arbitrary_index, context.integer_index))
    try:
        yield
    finally:
        _MINTING.reset(token)


@dataclass
class _Answer:
    """The arbitrary integers of one answer: the next free number, and the integer each
    variable's families of solutions are written with.

    The alternatives of one answer share their variable's integer, as the TI-Nspire's
    do: `SIN(x) = a` is `x = ASIN(a) + 2*pi*@n1 OR x = pi - ASIN(a) + 2*pi*@n1`.
    Variables that vary independently, as two angles of a system, have one each.
    """

    next: int
    integers: dict[str, sp.Symbol] = field(default_factory=dict)


#: The answer being solved, or None outside `one_answer`.
_ANSWER: ContextVar[_Answer | None] = ContextVar("answer", default=None)


@contextmanager
def one_answer(context: Context, expression: sp.Basic | None = None) -> Iterator[None]:
    """Solve what makes up one answer, sharing each variable's arbitrary integer, as
    `SOLVE` does the conjunctions of a disjunction. The integers start past the
    command's counter, the context's, and every `@nk` in `expression`, and are taken
    from the command's counter, so that the next answer starts past them. An answer
    solved inside another is part of it."""
    if _ANSWER.get() is not None:
        yield
        return
    minted = _MINTING.get()
    start = max(context.integer_index, 1 if minted is None else minted.next_integer)
    if expression is not None:
        start = max(start, _past_integers(expression))
    answer = _Answer(start)
    token = _ANSWER.set(answer)
    try:
        yield
    finally:
        _ANSWER.reset(token)
        if minted is not None:
            minted.next_integer = max(minted.next_integer, answer.next)


def _past_integers(expression: sp.Basic) -> int:
    """The number after the largest of the arbitrary integers in `expression`, or 1."""
    numbers = [
        int(symbol.name[len(INTEGER_PREFIX) :])
        for symbol in expression.free_symbols
        if is_arbitrary_integer(getattr(symbol, "name", ""))
    ]
    return max(numbers, default=0) + 1


def _integer_of(variable: sp.Symbol) -> sp.Symbol:
    """The arbitrary integer `@nk` that the families of solutions for `variable` in the
    answer being solved are written with, taken from its counter the first time."""
    answer = _ANSWER.get()
    if answer is None:
        answer = _Answer(1)
    integer = answer.integers.get(variable.name)
    if integer is None:
        integer = sp.Symbol(f"{INTEGER_PREFIX}{answer.next}", integer=True)
        answer.next += 1
        answer.integers[variable.name] = integer
    return integer


def _is_integer_index(symbol: sp.Basic) -> bool:
    """Whether `symbol` is an arbitrary integer `@nk`, or the integer a family stands
    in for while it is found (see `_FAMILY_INDEX`)."""
    return symbol == _FAMILY_INDEX or (
        isinstance(symbol, sp.Symbol) and is_arbitrary_integer(symbol.name)
    )


def arbitrary(context: Context) -> sp.Symbol:
    """A new arbitrary constant `@k` from the command's counter."""
    minted = _MINTING.get()
    constants = _Constants(
        context.arbitrary_index
        if minted is None
        else max(minted.next, context.arbitrary_index)
    )
    constant = constants.fresh()
    if minted is not None:
        minted.next = constants.next
    return constant


@dataclass
class Within:
    """The real interval `[low, high]` that solutions are wanted in, while a solve
    confined to it runs, the entries left unsolved because they have more solutions in
    it than are listed (see `_too_many`), and whether the solve met a family of
    solutions or a periodic inequality, which a solve without bounds writes whole or
    leaves as it is."""

    bounds: tuple[sp.Basic, sp.Basic]
    unlisted: list[sp.Basic] = field(default_factory=list)
    periodic: bool = False


#: The interval of the solve being computed, or None for a solve without bounds.
_WITHIN: ContextVar[Within | None] = ContextVar("within", default=None)

#: The most solutions of an equation that a solve within bounds lists, the members of
#: its families in the bounds: as many as the roots of a polynomial of degree 1000.
#: Listing a value takes a few milliseconds, and checking it against the other relations
#: of a conjunction a few more, so the most take a few seconds.
_MOST_LISTED = 1000

#: The most ranges a solve within bounds lists: those of a periodic inequality, the
#: periods the bounds meet and the pieces in them, and the values in the bounds an
#: inequation excludes. Ranges are joined and intersected in a sort and one sweep (see
#: `_spans` and `_common`), but placing and writing one takes up to 20 milliseconds, so
#: the most take a few seconds, `SIN(x) > 0 AND COS(x) > 0` the longest.
_MOST_RANGES = 200


@dataclass
class Crowding:
    """Whether a solve left a relation unsolved for having more solutions in its bounds
    than are listed (see `_too_many`)."""

    crowded: bool = False


#: The record of the solve being computed whose caller asks whether it was crowded.
_CROWDING: ContextVar[Crowding | None] = ContextVar("crowding", default=None)


@contextmanager
def crowding() -> Iterator[Crowding]:
    """Record whether a solve leaves a relation unsolved for having more solutions in
    its bounds than are listed, such as `SIN(x) = 0` between 0 and 10000, or those read
    from its inequalities. `SOLUTIONS` then stays as written: the vector of the others
    would read as all of them."""
    record = Crowding()
    token = _CROWDING.set(record)
    try:
        yield record
    finally:
        _CROWDING.reset(token)


def _too_many(count: int, most: int = _MOST_LISTED) -> bool:
    """Whether `count` solutions, or ranges with `most` given as `_MOST_RANGES`, are more
    than a solve within bounds lists, noted for `crowding` where they are. Past the most
    the relation is left unsolved, as one with infinitely many solutions in the bounds
    is."""
    if count <= most:
        return False
    _crowded()
    return True


def _crowded() -> None:
    """Note for `crowding` that a relation is left unsolved for too many solutions."""
    record = _CROWDING.get()
    if record is not None:
        record.crowded = True


@contextmanager
def within(bounds: tuple[sp.Basic, sp.Basic]) -> Iterator[Within]:
    """Solve with the real solutions wanted in `bounds` only, for `SOLVE(u, x, a, b)`.

    A periodic equation then gives every member of each family of solutions in the
    bounds, rather than the whole family written with an arbitrary integer:
    `SIN(x) = 0` between 0 and 10 is `0`, `pi`, `2*pi` and `3*pi`. A periodic
    inequality gives its ranges in every period the bounds meet, and relations in the
    variable that must all hold give the solutions in the bounds common to them (see
    `_conjunction_within`). Where the members can't be placed exactly, as with a
    parameter or an infinite bound, or there are too many (see `_too_many`), the relation
    is left unsolved and noted in `unlisted`, so that no numeric search answers it with
    one root of many. The caller still cuts the solutions to the bounds.
    """
    region = Within(bounds)
    token = _WITHIN.set(region)
    try:
        yield region
    finally:
        _WITHIN.reset(token)


def solutions(
    expression: sp.Basic,
    context: Context | None = None,
    variables: Sequence[str] = (),
    bounds: tuple[sp.Basic, sp.Basic] | None = None,
    divisors: Sequence[sp.Basic] = (),
    real: bool = False,
) -> tuple[sp.Basic, ...]:
    """The entries `expression` solves to, one per worksheet line.

    `variables` lists the variables to solve for; if empty, the most main ones are
    used, one per equation. `bounds` confines the solutions of one equation or
    inequality: an equation is searched for numerically, and an identity or a range is
    cut to them. None leaves the search to the precision mode. `divisors` are what the
    equation divided by before Simplify cancelled anything: a value making one zero is
    not a solution. `real` drops solutions known to have an imaginary component, and
    writes one that is real for some values of the parameters only under the condition
    that it is (see `_real_where`).

    A solution written with a function the notation has no name for, such as sympy's
    inverse error function, is no answer, since it couldn't be typed back: the
    equation is then left unsolved.

    An assignment or a definition is solved for what it defines: `W(k) := k^2 - 4`
    solves `k^2 - 4 = 0`.
    """
    return outcome(expression, context, variables, bounds, divisors, real).entries


@dataclass(frozen=True)
class Outcome:
    """What solving found: the entries `solutions` returns, and the arbitrary constants
    minted for them. An entry `x = @k` with `@k` minted says that every value of `x`
    is a solution; `@k` in a system's solution is a free value."""

    entries: tuple[sp.Basic, ...]
    minted: frozenset[sp.Symbol]

    def is_arbitrary(self, value: sp.Basic) -> bool:
        return value in self.minted


def outcome(
    expression: sp.Basic,
    context: Context | None = None,
    variables: Sequence[str] = (),
    bounds: tuple[sp.Basic, sp.Basic] | None = None,
    divisors: Sequence[sp.Basic] = (),
    real: bool = False,
    commit: bool = True,
) -> Outcome:
    """`solutions` with the constants it minted. With `commit` off, the constants are not
    taken from the command's counter, for a caller that shows none of them. The
    arbitrary integers of families of solutions, which every caller shows, always
    are (see `one_answer`)."""
    if isinstance(expression, (Assign, FunDef)):
        expression = expression.args[-1]
    context = context or Context()
    minted = _MINTING.get()
    constants = _Constants(
        context.arbitrary_index
        if minted is None
        else max(minted.next, context.arbitrary_index)
    )
    if not variables and not _named_in(expression):
        # An equation whose variable cancelled out, like `x/x = 1`, is still in that
        # variable via its divisors, and is solved by any value of it.
        divided = {name for divisor in divisors for name in _named_in(divisor)}
        variables = main_order(divided, context.order)[:1]
    try:
        with one_answer(context, expression):
            found = _solutions(
                expression,
                context,
                tuple(variables),
                bounds,
                tuple(divisors),
                constants,
                real,
            )
        if any(_unnamed(answer) for answer in found):
            return Outcome(_unsolvable(expression, context), frozenset())
        if real and variables:
            found = _real_where(found, variables, context, expression, divisors)
        if minted is not None and commit:
            minted.next = constants.next
        return Outcome(found, frozenset(constants.minted))
    except Exception:
        # The engine never raises on parser output, and "can't solve this" is an
        # answer, not a failure: the residual equation says exactly what is known.
        return Outcome(_unsolvable(expression, context), frozenset())


def _unnamed(answer: sp.Basic) -> bool:
    """Whether `answer` holds a call the notation has no name for. A `Piecewise` is
    written as an `IF`."""
    return any(
        spelling(call) is None and not isinstance(call, sp.Piecewise)
        for call in answer.atoms(sp.Function)
    )


def solution_variables(
    expression: sp.Basic, context: Context, count: int = 1
) -> tuple[sp.Symbol, ...]:
    """The `count` most main variables, for when the user names none."""
    names = main_order(_named_in(expression), context.order)
    symbols = _symbols_of(expression)
    return tuple(symbols.get(name, sp.Symbol(name)) for name in names[:count])


def equations_of(expression: sp.Basic) -> tuple[Relational, ...] | None:
    """The equations of a system, or None if this isn't a system.

    A system is a vector of relations or expressions, an expression meaning `u = 0`, as
    in `EXACT_EIGENVECTOR` in VECTOR.MTH. A matrix is a system of all its elements, so an
    equation between matrices, such as `[[1, 2], [3, 4]] . [[x], [y]] = [[5], [6]]` with
    column vectors, is the system of the equations between their elements. An element
    that stands for several relations adds each of them: a vector of relations, a
    conjunction, or an equation between vectors of one length, so that `[[x, y] = [1,
    2], z = 3]` and `[x = 1 AND y = 2, z = 3]` are the system `[x = 1, y = 2, z = 3]`. A
    vector holding anything else beside other elements, or truth values, isn't a system.
    """
    elements = _elements(expression)
    if elements and all(isinstance(e, Vector) for e in elements):
        elements = [leaf for e in elements for leaf in _elements(e)]
    if not elements:
        return None
    equations: list[Relational] = []
    for element in elements:
        if _equatable(element):
            equations.append(
                element
                if isinstance(element, Relational)
                else _relation(sp.Eq, element, sp.Integer(0))
            )
            continue
        relations = _relations_in(element)
        if relations is None:
            return None
        equations.extend(relations)
    return tuple(equations)


def _relations_in(element: sp.Basic) -> list[Relational] | None:
    """The relations an element of a system holds, as `equations_of` reads them, or None
    if it is not a relation, a vector or conjunction of them, or an equation between
    vectors of one length."""
    if isinstance(element, (Vector, sp.And)):
        parts: Iterable[sp.Basic] = element.args
    elif _between_vectors(element):
        if len(element.lhs.args) != len(element.rhs.args):
            return None
        parts = [
            _relation(sp.Eq, one, other)
            for one, other in zip(element.lhs.args, element.rhs.args, strict=True)
        ]
    elif isinstance(element, Relational):
        return [element]
    else:
        return None
    found: list[Relational] = []
    for part in parts:
        relations = _relations_in(part)
        if relations is None:
            return None
        found.extend(relations)
    return found or None


def _between_vectors(element: sp.Basic) -> bool:
    """Whether `element` is an equation between two vectors."""
    return (
        isinstance(element, sp.Equality)
        and isinstance(element.lhs, Vector)
        and isinstance(element.rhs, Vector)
    )


def _equatable(element: sp.Basic) -> bool:
    """Whether a vector element can be one equation of a system."""
    if isinstance(element, Relational):
        return not _between_vectors(element)
    return isinstance(element, sp.Expr) and not isinstance(element, Vector)


def oriented(solved: sp.Basic) -> sp.Basic:
    """A solved relation with the variable on the left: sympy's `-3 < x` becomes `x > -3`.
    Simplify uses this for ranges too.
    """
    if isinstance(solved, sp.And | sp.Or):
        return solved.func(*(oriented(part) for part in solved.args))
    if isinstance(solved, Relational) and solved.lhs.is_number:
        return solved.reversed
    return solved


# -- dispatch on the kind of problem ------------------------------------------


def _solutions(
    expression: sp.Basic,
    context: Context,
    variables: tuple[str, ...],
    bounds: tuple[sp.Basic, sp.Basic] | None,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...]:
    if isinstance(expression, sp.And) and any(
        isinstance(operand, sp.Or) for operand in expression.args
    ):
        # A solution under conditions, `(x = -2 OR x = 2) AND a = b`, is the
        # disjunction of the conjunctions it distributes to.
        expression = sp.to_dnf(expression)
    if isinstance(expression, sp.Or):
        return _disjunction(
            expression, context, variables, bounds, divisors, constants, real
        )
    if isinstance(expression, BooleanAtom):
        return _truth_value(expression, context, variables, bounds, constants)
    if isinstance(expression, Boolean) and not isinstance(
        expression, (Relational, sp.And, sp.Symbol)
    ):
        # Any other statement, as an implication, has no residual to set to zero: it
        # stays as it is.
        return (expression,)
    equations = equations_of(expression)
    if equations is None and isinstance(expression, sp.And):
        equations = equations_of(Vector(*expression.args))
    if any(unsatisfiable(relation) for relation in equations or (expression,)):
        return () if _chosen(expression, context, variables, 1) else (sp.false,)
    if bounds is None:
        parted = _in_parts(expression, equations, context, variables, constants)
        if parted is not None:
            return parted
    if equations is not None:
        return _system(equations, context, variables, constants, real, bounds)
    return _scalar(expression, context, variables, bounds, divisors, constants, real)


def _truth_value(
    value: BooleanAtom,
    context: Context,
    variables: tuple[str, ...],
    bounds: tuple[sp.Basic, sp.Basic] | None,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """A relation decided `true` or `false`, solved: false has no solutions, and true
    every value of the variable, in the bounds where they are given. With no variable
    to solve for, the value is the answer."""
    chosen = _chosen(value, context, variables, 1)
    if not chosen:
        return (value,)
    if value is sp.false:
        return ()
    if bounds is not None and bounds != (-sp.oo, sp.oo):
        return _everything_within(chosen[0], bounds, context, constants)
    return (_equated(chosen[0], constants.fresh(), context),)


def _disjunction(
    expression: sp.Or,
    context: Context,
    variables: tuple[str, ...],
    bounds: tuple[sp.Basic, sp.Basic] | None,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...]:
    """A disjunction solved as the solutions of each disjunct, as `SOLVE` writes them:
    `x = 9/8 OR x = 0` is the entries `x = 0` and `x = 9/8`. Each disjunct is solved
    for the same variables, chosen for the whole as for the largest of them, the
    values of a single variable are listed in the order of an equation's, and ranges
    of it that contain or overlap one another are joined (see `merged_ranges`). The
    entries of a single variable are listed as `_entries_along_the_line` puts them, the
    entries of several in the order of the disjuncts."""
    disjuncts = disjuncts_of(expression)
    if not variables:
        count = max(len(conjuncts_of(disjunct)) for disjunct in disjuncts)
        chosen = solution_variables(expression, context, count)
        variables = tuple(variable.name for variable in chosen)
    entries: list[sp.Basic] = []
    for disjunct in disjuncts:
        for entry in _solutions(
            disjunct, context, variables, bounds, divisors, constants, real
        ):
            if entry not in entries:
                entries.append(entry)
    sides = {entry.lhs for entry in entries if isinstance(entry, sp.Equality)}
    if len(sides) == 1 and all(isinstance(entry, sp.Equality) for entry in entries):
        (variable,) = sides
        if isinstance(variable, sp.Symbol):
            values = _ordered(merged_values([entry.rhs for entry in entries]))
            return tuple(_equated(variable, value, context) for value in values)
    if len(variables) == 1:
        (variable,) = _chosen(expression, context, variables, 1)
        places = [
            index
            for index, entry in enumerate(entries)
            if not isinstance(entry, sp.Equality) and solved_range(entry, variable)
        ]
        merged = merged_ranges([entries[index] for index in places], variable, context)
        if merged == (sp.true,):
            return (_equated(variable, constants.fresh(), context),)
        if merged is not None:
            rest = [entry for index, entry in enumerate(entries) if index not in places]
            rest[places[0] : places[0]] = merged
            entries = rest
        return tuple(_entries_along_the_line(entries, variable))
    return tuple(entries)


def _entries_along_the_line(
    entries: list[sp.Basic], variable: sp.Symbol
) -> list[sp.Basic]:
    """The entries of a disjunction in `variable` in output order: the values and ranges
    with number ends first, by where they start on the real line and then by where they
    end (`x < 3`, `x = 5`, `x > 7`), as an inequality's solutions are listed. The other
    entries follow in the order of their sort keys, as `_ordered` puts values that
    aren't numbers after the numbers."""

    def place(entry: sp.Basic) -> tuple[int, float, float, tuple]:
        region = _region(entry, variable)
        if region is None or region is sp.S.EmptySet:
            return (1, 0.0, 0.0, sp.default_sort_key(entry))
        return (0, float(region.inf), float(region.sup), ())

    return sorted(entries, key=place)


def merged_values(values: Sequence[sp.Basic]) -> list[sp.Basic]:
    """The solutions of one variable found apart, as the disjuncts of a disjunction,
    with their families merged where they make up families of a shorter step, and the
    single solutions that are members of a family left in it (see `_merged_families`):
    `SIN(x) = 0 OR COS(x) = 0` is `x = pi*@n1/2`. Only families written with one
    arbitrary integer and without a condition are merged; the rest stay as they are,
    in no particular order. A family under a condition, `IF(c, v)`, is written as the
    others are, multiplied out."""
    families: dict[sp.Symbol, list[_Family]] = {}
    others: list[sp.Basic] = []
    for value in values:
        family = _written_family(value)
        if family is None:
            inner = _family_guarded(value)
            if inner is not value and _written_family(inner) is not None:
                ((_, condition),) = value.args
                value = sp.Piecewise((sp.expand(inner, log=False), condition))
            others.append(value)
        else:
            integer, found = family
            families.setdefault(integer, []).append(found)
    if not families:
        return others
    merged = []
    for integer, found in families.items():
        kept, others = _merged_families(found, others)
        merged.extend(sp.expand(family.member(integer), log=False) for family in kept)
    return [*others, *merged]


def _written_family(value: sp.Basic) -> tuple[sp.Symbol, _Family] | None:
    """The arbitrary integer and the family of a solution written as `offset +
    step*@n1`, or None for any other value."""
    if isinstance(value, sp.Piecewise) or not isinstance(value, sp.Expr):
        return None
    integers = [
        symbol
        for symbol in value.free_symbols
        if isinstance(symbol, sp.Symbol) and is_arbitrary_integer(symbol.name)
    ]
    if len(integers) != 1:
        return None
    (integer,) = integers
    try:
        polynomial = sp.Poly(value, integer)
    except Exception:
        return None
    if polynomial.degree() != 1:
        return None
    step, offset = polynomial.all_coeffs()
    if step.is_zero is not False:
        return None
    return integer, _Family(offset, step)


def merged_ranges(
    entries: Sequence[sp.Basic], variable: sp.Symbol, context: Context
) -> tuple[sp.Basic, ...] | None:
    """The ranges of `variable` that `entries` say it is in, with each range that
    contains or overlaps another joined with it, in increasing order, or None if none
    does or an entry isn't a range with number ends. `true` where they join into every
    value.

    As in Derive 6.10, `x < 1 OR -7 < x < -6` is `x < 1`, `0 < x < 2 OR 1 < x < 3` is `0 <
    x < 3` and `x < 1 OR x <= 1` is `x <= 1`.
    """
    if len(entries) < 2:
        return None
    regions = [_region(entry, variable) for entry in entries]
    if any(region is None or region.is_FiniteSet for region in regions):
        return None
    joined = _swept_union(regions)
    pieces = len(joined.args) if isinstance(joined, sp.Union) else 1
    if pieces >= len(entries):
        return None
    if _is_everything(joined):
        return (sp.true,)
    return _ranges(joined, variable, context, _Constants())


def _swept_union(sets: Sequence[sp.Set]) -> sp.Set:
    """The union of `sets`, intervals and finite sets of real numbers, its pieces in
    increasing order (see `_spans`), or sympy's union of them where the pieces can't be
    put in order."""
    spans = _spans(sets)
    return sp.Union(*sets) if spans is None else _set_of(spans)


@dataclass(frozen=True)
class _Span:
    """An interval of real numbers, or a single number, by its ends and whether each is
    open."""

    low: sp.Basic
    high: sp.Basic
    low_open: bool
    high_open: bool

    @property
    def set(self) -> sp.Set:
        return sp.Interval(self.low, self.high, self.low_open, self.high_open)


class _Undecided(Exception):
    """Two ends of intervals that can't be compared exactly."""


def _order(low: sp.Basic, high: sp.Basic) -> int:
    """The sign of `high - low`, ends of intervals that may be infinite, where it is
    proved (see `positivity`); `_Undecided` where it isn't."""
    if low == high:
        return 0
    if low is sp.S.NegativeInfinity or high is sp.S.Infinity:
        return 1
    if low is sp.S.Infinity or high is sp.S.NegativeInfinity:
        return -1
    sign = positivity.sign(high - low)
    if sign is None:
        raise _Undecided
    return sign


def _spans(sets: Sequence[sp.Set]) -> list[_Span] | None:
    """The pieces of the union of `sets`, intervals and finite sets of real numbers,
    disjoint and in increasing order, or None where they can't be told exactly.

    The pieces are put in order by approximations of their left ends, and each is
    joined with the one before it where the two overlap or touch, which is proved
    exactly, as is the order. That is a sort and one sweep, where sympy's union takes
    time quadratic in the number of pieces: the ranges of a periodic inequality in a
    thousand periods would take it minutes.
    """
    pieces: list[_Span] = []
    for one in sets:
        for piece in _pieces(one):
            if isinstance(piece, sp.FiniteSet):
                pieces.extend(_Span(value, value, False, False) for value in piece.args)
            elif isinstance(piece, sp.Interval):
                pieces.append(
                    _Span(
                        piece.start,
                        piece.end,
                        bool(piece.left_open),
                        bool(piece.right_open),
                    )
                )
            elif piece is not sp.S.EmptySet:
                return None
    starts = []
    for piece in pieces:
        number = (
            -math.inf
            if piece.low is sp.S.NegativeInfinity
            else _approximately(piece.low)
        )
        if number is None:
            return None
        # Of the pieces beginning at one number, the one that holds it comes first, to
        # join both those that end there and those that begin there open.
        starts.append((number.real, piece.low_open))
    order = sorted(range(len(pieces)), key=starts.__getitem__)
    joined = [pieces[index] for index in order[:1]]
    try:
        for index in order[1:]:
            piece, last = pieces[index], joined[-1]
            gap = _order(last.high, piece.low)
            if gap > 0 or gap == 0 and last.high_open and piece.low_open:
                # A piece past the last one comes after all of them.
                joined.append(piece)
                continue
            # A piece that reaches back to the last one must begin where it does or
            # after, which the approximations don't prove.
            begins = _order(last.low, piece.low)
            if begins < 0:
                raise _Undecided
            reach = _order(last.high, piece.high)
            high, high_open = (
                (piece.high, piece.high_open)
                if reach > 0
                else (last.high, last.high_open and (reach < 0 or piece.high_open))
            )
            low_open = last.low_open and (begins > 0 or piece.low_open)
            joined[-1] = _Span(last.low, high, low_open, high_open)
    except _Undecided:
        return None
    return joined


def _set_of(spans: Sequence[_Span]) -> sp.Set:
    """The union of `spans`, disjoint and in increasing order, written as they are."""
    pieces = [span.set for span in spans]
    if not pieces:
        return sp.S.EmptySet
    return pieces[0] if len(pieces) == 1 else sp.Union(*pieces, evaluate=False)


def _common(one: list[_Span], other: list[_Span]) -> list[_Span] | None:
    """The pieces of the intersection of two unions given by their pieces as `_spans`
    gives them, in increasing order, or None where ends can't be compared exactly. Each
    piece is intersected only with the pieces of the other union that may overlap it,
    so the time is linear in their number, where sympy's intersection of the unions
    takes time quadratic in it."""
    common: list[_Span] = []
    first = second = 0
    try:
        while first < len(one) and second < len(other):
            left, right = one[first], other[second]
            begins = _order(left.low, right.low)
            low, low_open = (
                (right.low, right.low_open)
                if begins > 0
                else (left.low, left.low_open or (begins == 0 and right.low_open))
            )
            # The piece that ends first meets no later piece of the other union.
            ends = _order(left.high, right.high)
            high, high_open = (
                (right.high, right.high_open)
                if ends < 0
                else (left.high, left.high_open or (ends == 0 and right.high_open))
            )
            width = _order(low, high)
            if width > 0 or width == 0 and not (low_open or high_open):
                common.append(_Span(low, high, low_open, high_open))
            if ends >= 0:
                first += 1
            if ends <= 0:
                second += 1
    except _Undecided:
        return None
    return common


def absorbed_points(
    points: Sequence[sp.Basic],
    entries: Sequence[sp.Basic],
    variable: sp.Symbol,
    context: Context,
) -> tuple[list[sp.Basic], tuple[sp.Basic, ...]] | None:
    """The values of `variable` in `points` that the ranges `entries` don't take in, and
    the ranges with the others taken in, or None if they take in none or an entry isn't
    a range with number ends.

    A point inside a range is part of it, as in Derive 6.10, where `SOLVE(x = 2 OR x >
    1, x)` is `x > 1`, and a point at the open end of a range closes it: `x = 1 OR x >
    1` is `x >= 1`.
    """
    numbers = [
        value
        for value in points
        if value.is_number and not value.free_symbols and value.is_extended_real
    ]
    if not numbers or not entries:
        return None
    regions = [_region(entry, variable) for entry in entries]
    if not all(isinstance(region, sp.Interval) for region in regions):
        # An inequation `x /= 5` would be written as two ranges.
        return None
    joined = _swept_union([*regions, sp.FiniteSet(*numbers)])
    pieces = _pieces(joined)
    left = {value for piece in pieces if piece.is_FiniteSet for value in piece.args}
    absorbed = {value for value in numbers if value not in left}
    if not absorbed:
        return None
    # The pieces are disjoint and in order already.
    ranges = [piece for piece in pieces if not piece.is_FiniteSet]
    written = _ranges(sp.Union(*ranges, evaluate=False), variable, context, _Constants())
    if written is None:
        return None
    return [value for value in points if value not in absorbed], written


def _in_parts(
    expression: sp.Basic,
    equations: tuple[Relational, ...] | None,
    context: Context,
    variables: tuple[str, ...],
    constants: _Constants,
) -> tuple[sp.Basic, ...] | None:
    """Complex equations in variables declared real, solved as the system of their real
    and imaginary parts, or None if that doesn't apply.

    With `x` and `y` declared Real, `3*x - (2 + #i)*y = -3*#i` is the two equations
    `3*x - 2*y = 0` and `-y = -3`. A variable declared Complex that the equation takes
    the conjugate, real or imaginary part of is two real unknowns: `(1 + #i)*z + (2 -
    #i)*CONJ(z) = -3*#i` is solved by `z = 2 + 3*#i`, and so is one it takes the
    absolute value of: `ABS(z) + z = 3 + 4*#i` by `z = -7/6 + 4*#i`. This applies only
    where each equation splits into two that aren't trivial, so `ABS(z - 1) = 2`, a
    circle, is not split.
    """
    if equations is None:
        if not isinstance(expression, sp.Equality):
            return None
        equations = (expression,)
    if not all(isinstance(equation, sp.Equality) for equation in equations):
        return None
    joined = Vector(*equations)
    if variables:
        symbols = _symbols_of(joined)
        chosen = [symbols.get(name) for name in variables]
        if any(symbol is None for symbol in chosen):
            return None
    else:
        chosen = list(solution_variables(joined, context, len(equations)))
    residuals = [_residual(equation) for equation in equations]
    declared = [context.domains.get(symbol.name) for symbol in chosen]
    kinds = {None if domain is None else domain.kind for domain in declared}
    replaced: dict[sp.Symbol, sp.Basic] = {}
    unknowns: list[sp.Symbol] = []
    if kinds == {DomainKind.REAL}:
        if len(chosen) <= len(equations) or not any(r.has(sp.I) for r in residuals):
            return None
        unknowns = list(chosen)
    elif kinds == {DomainKind.COMPLEX}:
        if len(chosen) != len(equations):
            return None
        if not any(r.has(sp.conjugate, sp.re, sp.im, sp.Abs) for r in residuals):
            return None
        for symbol in chosen:
            real_part = sp.Dummy(f"{symbol.name}_re", real=True)
            imaginary_part = sp.Dummy(f"{symbol.name}_im", real=True)
            replaced[symbol] = real_part + sp.I * imaginary_part
            unknowns += [real_part, imaginary_part]
    else:
        return None
    parts = []
    try:
        for residual in residuals:
            written = sp.expand_complex(residual.xreplace(replaced))
            for part in written.as_real_imag():
                if part.has(sp.re, sp.im, sp.conjugate):
                    return None
                parts.append(sp.expand(part))
    except Exception:
        return None
    if any(part.is_zero for part in parts):
        return None
    solved = _linear(parts, tuple(unknowns), constants)
    if solved is None:
        split = _nonlinear(parts, tuple(unknowns))
        if split is None or split[1]:
            return None
        solved = split[0]
    if not solved:
        return None
    rooted = any(
        power.has(*unknowns) and not power.exp.is_integer
        for part in parts
        for power in part.atoms(sp.Pow)
    )
    answers = []
    for mapping in solved:
        values = [
            replaced[symbol].xreplace(mapping)
            if replaced
            else mapping.get(symbol, symbol)
            for symbol in chosen
        ]
        if any(value.has(*unknowns) for value in values):
            return None
        values = [sp.expand(value) for value in values]
        if rooted:
            holds = _parts_hold(parts, mapping)
            if holds is None:
                return None
            if holds is sp.false:
                continue
            if holds is not sp.true:
                values = [sp.Piecewise((value, holds)) for value in values]
        relations = [
            _equated(symbol, value, context) for symbol, value in zip(chosen, values)
        ]
        single = len(relations) == 1 and equations == (expression,)
        answers.append(relations[0] if single else Vector(*relations))
    return tuple(answers) or None


def _parts_hold(
    parts: list[sp.Basic], mapping: dict[sp.Symbol, sp.Basic]
) -> sp.Basic | None:
    """The condition under which the candidate `mapping` makes every one of `parts`
    vanish: true, false, a relation in the parameters they depend on, or None if that
    can't be decided.

    The modulus of a complex unknown is a square root in its parts, and squaring that
    away can bring in a value that is a solution only for some values of a parameter:
    `ABS(z) + z = a + 4*#i` gives `a/2 - 8/a + 4*#i`, a solution where `a > 0`. A part
    that substitution doesn't prove zero is decided by `_isolated_root_guard`, as an
    equation in one of the unknowns under its root with the others at their values.
    """
    conditions = []
    for part in parts:
        try:
            check = sp.simplify(part.xreplace(mapping))
        except Exception:
            return None
        if check.is_zero:
            continue
        if not check.free_symbols:
            if check.is_zero is False:
                return sp.false
            return None
        under = [
            unknown
            for unknown in mapping
            if any(
                power.exp == sp.S.Half and power.has(unknown)
                for power in part.atoms(sp.Pow)
            )
        ]
        if not under:
            return None
        unknown = under[0]
        others = {key: value for key, value in mapping.items() if key != unknown}
        value = mapping[unknown]
        guarded = _isolated_root_guard(part.xreplace(others), unknown, value)
        if guarded is None:
            return None
        if guarded is sp.S.EmptySet:
            return sp.false
        if guarded != value:
            conditions.append(guarded.args[0][1])
    return sp.And(*conditions)


def _scalar(
    expression: sp.Basic,
    context: Context,
    variables: tuple[str, ...],
    bounds: tuple[sp.Basic, sp.Basic] | None,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...]:
    """One equation or inequality, solved for one variable.

    Inequalities are already solved over the reals, so `real` has no effect on them.
    With `bounds` their ranges are cut to them.
    """
    chosen = _chosen(expression, context, variables, 1)
    if not chosen:
        return _unsolvable(expression, context)
    variable = chosen[0]
    if isinstance(expression, Relational) and not isinstance(expression, sp.Equality):
        if bounds is None or bounds == (-sp.oo, sp.oo):
            found = _inequality(expression, variable, context, constants)
        else:
            with within(bounds):
                found = _inequality(expression, variable, context, constants)
        if bounds is None:
            return found
        return _bounded_ranges(found, variable, bounds, context, constants)
    sides = (
        (expression.lhs, expression.rhs)
        if isinstance(expression, Relational)
        else (expression,)
    )
    if any(isinstance(side, PlusMinus) for side in sides):
        # A side that is either of two values, as `x = ±pi/2`, stays as written.
        return (expression,)
    residual = _residual(expression)
    reduced = None if bounds is not None else _parameter_factors(residual, variable)
    if reduced is None:
        return _equation(residual, variable, context, bounds, divisors, constants, real)
    found = _equation(reduced, variable, context, None, divisors, constants, real)
    if any(_is_identity(entry, variable, constants) for entry in found):
        return found
    conditions = parameter_conditions(residual, (variable,), context, divisors)
    return found + tuple(
        condition for condition in conditions if condition not in found
    )


#: The heads whose limits may be infinite while their value is finite, and the
#: conditional, infinite in some cases only.
_OVER_LIMITS = (sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.Piecewise)


def unsatisfiable(relation: sp.Basic) -> bool:
    """Whether `relation` is an equation that no value of its variables satisfies, for
    a side that holds an infinity or `?` outside the limits of an integral, sum,
    product or limit and outside a conditional's cases: `TAN(2*a) = 4*SQRT(3)/0` is
    `TAN(2*a) = ±inf`, but `y = INT(#e^(-s*t), t, 0, inf)` has no infinite side, nor
    has its value `y = IF(s > 0, 1/s, inf)`. `SOLVE` and the soLve command both answer
    that such an equation has no solution.

    Derive 6.10 gives `a = 3*pi/4 OR a = -pi/4 OR a = pi/4` for `SOLVE(TAN(2*a) = inf,
    a)`, the same with `a = -3*pi/4` for `SOLVE(TAN(2*a) = 1/0, a)`, and `x = ±inf` for
    `SOLVE(x^2 = inf, x)` and for `SOLVE(1/x = 0, x)`. Rederive gives `false` for each
    (for `1/x = 0` because its numerator has no zero): TAN has no value at its poles, and
    `inf` is not a value `x` can take. Derive's first two answers disagree with each
    other. This departure is the maintainer's decision, made after reviewing Derive's
    answer; don't change it to follow Derive without asking.
    """
    if not isinstance(relation, sp.Equality):
        return False
    return any(_unbounded_side(side) for side in relation.args)


def _unbounded_side(side: sp.Basic) -> bool:
    """Whether `side` holds an infinity or `?` where `unsatisfiable` looks for one."""
    if side.has(*_OVER_LIMITS):
        side = side.replace(
            lambda found: isinstance(found, _OVER_LIMITS), lambda found: sp.Dummy()
        )
    return side.has(sp.zoo, sp.oo, -sp.oo, sp.nan)


def _parameter_factors(residual: sp.Basic, variable: sp.Symbol) -> sp.Basic | None:
    """`residual` without the factors of its numerator free of `variable`, or None if it
    has none but numbers. Those factors give the conditions on the parameters (see
    `parameter_conditions`); the rest is solved for `variable`."""
    if not residual.has(variable) or not residual.free_symbols - {variable}:
        return None
    try:
        numerator, denominator = sp.fraction(sp.together(residual))
        coefficient, factors = sp.factor_list(numerator)
    except Exception:
        return None
    if all(factor.has(variable) or factor.is_number for factor, _ in factors):
        return None
    kept = sp.Mul(
        *(
            factor**power
            for factor, power in factors
            if factor.has(variable) or factor.is_number
        )
    )
    return coefficient * kept / denominator


def _cofactor(
    coefficient: sp.Basic,
    factors: list[tuple[sp.Basic, int]],
    denominator: sp.Basic,
    factor: sp.Basic,
) -> sp.Basic:
    """What multiplies the power of `factor` in a residual, the numerator of which
    factors as `coefficient` times `factors`: the rest, which must be defined where the
    factor's condition holds (see `parameter_conditions`)."""
    others = (other**power for other, power in factors if other != factor)
    return coefficient * sp.Mul(*others) / denominator


#: Functions without zeros.
_NEVER_ZERO = (sp.factorial, sp.gamma, sp.exp)


def _never_zero(value: sp.Basic) -> bool:
    """Whether `value` is a product of powers of functions without zeros and nonzero
    numbers: `n!/(k!*(n - k)!)`."""
    if isinstance(value, _NEVER_ZERO):
        return True
    if value.is_number:
        return value.is_zero is False
    if isinstance(value, sp.Mul):
        return all(_never_zero(factor) for factor in value.args)
    if isinstance(value, sp.Pow):
        return _never_zero(value.base)
    return False


def parameter_conditions(
    residual: sp.Basic,
    variables: Iterable[sp.Symbol],
    context: Context,
    divisors: Sequence[sp.Basic] = (),
) -> list[sp.Basic]:
    """The conditions on the parameters under which `residual`, an equation's, is zero
    for every value of the `variables`: one or more for each factor of its numerator in
    none of them. `Ieff^2*R*T = Imax^2*R*T/2` holds for any `Ieff` where `R = 0` or `T =
    0`. The factors are those of the numerator over the rationals, so a product of
    parameters is split, and a power counts once.

    Each factor gives its conditions as `_factor_conditions` says. Where the variables'
    coefficient divides by something that may vanish in a parameter none of these
    factors holds, solving them would lose the values at which the equation is
    undefined, so the condition is the coefficient, without its numeric factor,
    equated to zero: `a*x/(b - 1)` gives `a/(b - 1) = 0`, since at `a = 0` and `b = 1`
    no `x` solves it, and `a^2*x/(b - 1)` gives `a^2/(b - 1) = 0`, as in Derive 6.10.
    A divisor that can't vanish loses nothing: `a*x/(b^2 + 1)` gives `a = 0`. A divisor
    in the parameters of the factors is left to them: `a*b*x/(a - 1)` gives `a = 0` and
    `b = 0`.

    `divisors` are what the equation divided by as written, which `residual` may no
    longer show, and they count as its divisors: `a*x/ABS(a)`, `SIGN(a)*x` once
    simplified, gives no condition, since `SIGN(a)` vanishes only where `ABS(a)` does.

    Derive 6.10 drops the condition where the coefficient has a denominator: `SOLVE(a*x/(a
    - 1) = 0, x)` is `x = 0`, likewise with `a + 1`, `a^2 + 1` or `a*b` over `a - 1`, and
    `SOLVE((a - 1)*x/(a - 2) = 0, x)` is `x = 0`. Rederive gives `x = 0 OR a = 0` (and `b
    = 0`), and `x = 0 OR a = 1`: at `a = 0` the equation is `0 = 0`, which every `x`
    solves, as Derive's own `SOLVE(a*x = 0, x)` says. This departure is the maintainer's
    decision, made after reviewing Derive's answer; don't change it to follow Derive
    without asking.

    Derive 6.10 also gives `x = 0` for `SOLVE(a*x/(#e^a - b) = 0, x)`, whose divisor is
    in both the factor's parameter and another. Rederive gives `x = 0 OR a/(b - #e^a) =
    0`, for the same reason: at `a = 0` and `b = 2` the equation is `0 = 0`.
    """
    variables = tuple(variables)
    if not residual.has(*variables) or not residual.free_symbols - set(variables):
        return []
    # A divisor's variables are matched by name, which identifies them across Simplify.
    symbols = {symbol.name: symbol for symbol in residual.free_symbols}
    written = sp.Mul(
        *(
            divisor.xreplace(
                {
                    symbol: symbols[symbol.name]
                    for symbol in divisor.free_symbols
                    if getattr(symbol, "name", None) in symbols
                }
            )
            for divisor in divisors
        )
    )
    try:
        numerator, denominator = sp.fraction(sp.together(residual))
        coefficient, factors = sp.factor_list(numerator)
        below = sp.factor_list(denominator)[1]
        below += [
            (factor, power)
            for factor, power in sp.factor_list(written)[1]
            if all(factor != other for other, _ in below)
        ]
    except Exception:
        return []
    free = [
        (factor, power)
        for factor, power in factors
        if not factor.has(*variables) and not factor.is_number
    ]
    vanishing = [
        (factor, power)
        for factor, power in below
        if not factor.has(*variables)
        and not factor.is_number
        and _may_vanish(factor, context)
    ]
    conditions: list[sp.Basic] = []
    over = [divisor for divisor, _ in vanishing]
    for factor, _ in free:
        rest = _cofactor(coefficient, factors, denominator * written, factor)
        for condition in _factor_conditions(factor, rest, over, context):
            if condition not in conditions:
                conditions.append(condition)
    if not conditions:
        return []
    named = set().union(*(factor.free_symbols for factor, _ in free))
    if any(not divisor.free_symbols <= named for divisor, _ in vanishing):
        numerator_part = sp.Mul(
            *(factor**power for factor, power in free if not _never_zero(factor))
        )
        denominator_part = sp.Mul(*(divisor**power for divisor, power in vanishing))
        return [
            _relation(
                sp.Eq,
                scalar_form(numerator_part / denominator_part, context),
                sp.Integer(0),
            )
        ]
    return conditions


def _factor_conditions(
    factor: sp.Basic,
    rest: sp.Basic,
    over: list[sp.Basic],
    context: Context,
) -> list[sp.Basic]:
    """The conditions on the parameters that `factor`, a factor of an equation's
    residual in none of the variables, gives: under each, `factor*rest` is zero for
    every value of the variables. `over` are the divisors of the residual in none of
    the variables that may vanish.

    A factor in one parameter is solved for the values of the parameter, real unless it
    is declared complex, where they can be listed exactly (see `parameter_values`):
    `(x - 1)*(a^2 - 2)` gives `a = -SQRT(2)` and `a = SQRT(2)`, `(x - 1)*LN(a)` gives `a
    = 1`, and `a^2 + 1` none, as in Derive 6.10. A value at which `rest` is undefined is
    no solution, nor made one by the limit there: `a*x/(#e^a - 1)` is 0/0 at `a = 0`.

    A periodic factor is not solved, and is written as an unsolved equation is:
    `3*SIN(2*t)` gives `SIN(2*t) = 0`. Where `rest` divides by something in its
    parameter that may vanish, solving it could lose the values where that is zero, so
    the condition is the factor over those divisors: `SIN(a)*x/a` gives `SIN(a)/a = 0`,
    and `COS(a)*x/a` gives `COS(a)/a = 0`, as in Derive 6.10, though no zero of `COS(a)`
    is one of `a`. A factor in one parameter that can't be solved exactly is unsolved too,
    where `rest` is defined at every value of the parameter.

    A factor in several parameters stays as it is, `a - b = 0`, where `rest` is shown
    defined at its zeros for most values of the other symbols (see `_defined_at_zeros`).

    None hold where the factor provably has no zero, as a variable declared positive,
    a factorial, a gamma function or an exponential.

    Derive 6.10 drops the condition `#e^a - 2 = 0`: `SOLVE((x - 1)*(#e^a - 2) = 0, x)` is
    `x = 1`, likewise with 3, though its own `SOLVE(#e^a = 2, a)` finds `a = LN(2)`.
    Rederive gives `x = 1 OR a = LN(2)`: at `a = LN(2)` the equation is `0 = 0`, which
    every `x` solves. And where the parameter occurs more than once, Derive only
    rearranges the factor: `SOLVE((x - 1)*(a^2 - 3*a + 2) = 0, x)` is `x = 1 OR a^2 - 3*a
    = -2`. Rederive solves it exactly, `x = 1 OR a = 1 OR a = 2`, as Derive itself solves
    `a^2 - 2`. Both departures are the maintainer's decisions, made after reviewing
    Derive's answers; don't change them to follow Derive without asking.

    Derive 6.10 drops an unsolved periodic factor too: `SOLVE((x - 1)*(2*SIN(a) - 1) =
    0, x)` is `x = 1`. Rederive gives `x = 1 OR 2*SIN(a) = 1`: at `a = pi/6` every `x`
    solves the equation.
    """
    if factor.is_zero is False or _never_zero(factor):
        return []
    samples = Converter(context).samples
    parameters = factor.free_symbols
    if len(parameters) > 1:
        if not _defined_at_zeros(factor, rest, samples):
            return []
        return [_relation(sp.Eq, scalar_form(factor, context), sp.Integer(0))]
    (parameter,) = parameters
    values = parameter_values(factor, parameter, context)
    if values is not None:
        return [
            _equated(parameter, value, context)
            for value in values
            if _defined_at(rest, {parameter: value}, samples)
        ]
    if not rest.has(parameter) or _defined_everywhere(rest, {parameter}):
        return [unsolved_equation(factor, context)]
    dividing = [divisor for divisor in over if divisor.has(parameter)]
    if dividing and periodic(factor, parameter):
        quotient = scalar_form(factor / sp.Mul(*dividing), context)
        return [_relation(sp.Eq, quotient, sp.Integer(0))]
    return []


def parameter_values(
    factor: sp.Basic, parameter: sp.Symbol, context: Context
) -> list[sp.Basic] | None:
    """The values of `parameter` at which `factor`, in that parameter alone, vanishes, in
    the order of an equation's solutions, or None where they can't be listed exactly:
    `factor` is periodic in it (see `periodic`), or an equation is left unsolved. Only
    real values count for a parameter that is real, as an undeclared one is: `a^3 - 2`
    vanishes at `2^(1/3)` alone, and `a^2 + 1` nowhere."""
    if periodic(factor, parameter):
        return None
    real = parameter.is_extended_real is True
    try:
        found = outcome(
            sp.Eq(factor, 0, evaluate=False),
            context,
            (parameter.name,),
            real=real,
            commit=False,
        )
    except Exception:
        return None
    values = []
    for entry in found.entries:
        if not (isinstance(entry, sp.Equality) and entry.lhs == parameter):
            return None
        value = entry.rhs
        if value.free_symbols or value.has(sp.Piecewise, sp.nan, sp.zoo):
            return None
        if real and value.is_extended_real is not True:
            return None
        values.append(value)
    return values


def _may_vanish(value: sp.Basic, context: Context) -> bool:
    """Whether `value`, in the parameters only, is not shown to be nonzero at every value
    of them: `a^2 + 1` and `#e^a` are nonzero for a real `a`."""
    if value.is_zero is False or _never_zero(value):
        return False
    if len(value.free_symbols) == 1:
        (parameter,) = value.free_symbols
        return parameter_values(value, parameter, context) != []
    return True


def _defined_at_zeros(factor: sp.Basic, rest: sp.Basic, samples: Samples) -> bool:
    """Whether `rest` is shown to be defined at the zeros of `factor`, a factor in
    several parameters, for most values of the other symbols, as an answer holds for
    most values of its parameters.

    Where the factor is linear in a parameter, the value that parameter takes at its
    zeros is substituted. There no divisor of `rest` may be identically zero in the
    other symbols, and nothing else in it may be undefined: `x/(#e^b - #e^a)` is
    undefined at every zero of `a - b`, while `x/(a - c)` is undefined at those zeros
    only where also `b = c`.

    Otherwise `rest` must be defined at every value of the factor's parameters (see
    `_defined_everywhere`).
    """
    parameters = sorted(factor.free_symbols, key=sp.default_sort_key)
    if not rest.has(*parameters):
        return True
    zeros = _listed_zeros(factor, parameters)
    if zeros is not None:
        return all(_defined_at(rest, zero, samples) for zero in zeros)
    return _defined_everywhere(rest, set(parameters))


def _listed_zeros(
    factor: sp.Basic, parameters: list[sp.Symbol]
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The zeros of `factor`, in several `parameters`, as substitutions, or None if
    they can't be listed exactly.

    A factor linear in one of the parameters is zero where that one is a function of
    the others. Where its slope vanishes too, so would the offset, which they would
    share as a factor, but the factors are irreducible.
    """
    for parameter in parameters:
        polynomial = _polynomial(factor, parameter)
        if polynomial is not None and polynomial.degree() == 1:
            slope, offset = polynomial.all_coeffs()
            return [{parameter: -offset / slope}]
    return None


def _defined_at(
    rest: sp.Basic, zero: dict[sp.Symbol, sp.Basic], samples: Samples
) -> bool:
    """Whether `rest` is shown defined at `zero` for most values of its other symbols:
    no part of it is undefined there, and no divisor that `zero` changes is identically
    zero in them."""
    try:
        if _undefined_at(rest, zero):
            return False
        for power in rest.atoms(sp.Pow):
            base, exponent = power.args
            if exponent.is_negative is not False and base.has(*zero):
                if not _not_identically_zero(base.xreplace(zero), samples):
                    return False
    except Exception:
        return False
    return True


def _not_identically_zero(value: sp.Basic, samples: Samples) -> bool:
    """Whether `value` is shown not identically zero: nonzero at some values of its
    symbols, though it may vanish at others, or a number proved nonzero."""
    if value.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return False
    if not value.free_symbols:
        return vanishes(value) is False
    return somewhere_nonzero(value, samples)


#: Functions defined at every argument.
_DEFINED_EVERYWHERE = (
    sp.exp,
    sp.sin,
    sp.cos,
    sp.sinh,
    sp.cosh,
    sp.Abs,
    sp.sign,
    sp.re,
    sp.im,
    sp.conjugate,
    sp.floor,
    sp.ceiling,
)


def _defined_everywhere(rest: sp.Basic, parameters: set[sp.Symbol]) -> bool:
    """Whether `rest` is shown to be defined at every value of the `parameters`, for most
    values of the other symbols: it is built from the parameters by operations defined
    everywhere, and divides only by what is nonzero by its form, or by a polynomial in
    the other symbols with a coefficient that is. `x - a` vanishes at a single `x`,
    whatever `a` is, while `SIN(a)*x + a` vanishes at every `x` where `a = 0`, and `a`
    alone vanishes at `a = 0`.
    """

    def defined(node: sp.Basic) -> bool:
        if not node.has(*parameters) or node.is_Symbol:
            return True
        if isinstance(node, (sp.Add, sp.Mul, *_DEFINED_EVERYWHERE)):
            return all(defined(argument) for argument in node.args)
        if not isinstance(node, sp.Pow):
            return False
        base, exponent = node.args
        if exponent.has(*parameters) or not defined(base):
            return False
        if exponent.is_nonnegative:
            return True
        if exponent.is_negative is not True:
            return False
        if base.is_zero is False or _never_zero(base):
            return True
        others = base.free_symbols - parameters
        if not others:
            return False
        try:
            coefficients = sp.Poly(
                base, *sorted(others, key=sp.default_sort_key)
            ).coeffs()
        except Exception:
            return False
        return any(
            coefficient.is_zero is False or _never_zero(coefficient)
            for coefficient in coefficients
        )

    return defined(rest)


def _is_identity(entry: sp.Basic, variable: sp.Symbol, constants: _Constants) -> bool:
    """Whether `entry` says every value of `variable` is a solution."""
    return (
        isinstance(entry, sp.Equality)
        and entry.lhs == variable
        and entry.rhs in constants.minted
    )


def _chosen(
    expression: sp.Basic,
    context: Context,
    variables: tuple[str, ...],
    count: int,
) -> tuple[sp.Symbol, ...]:
    """The variables to solve for: the user's choices, or the most main ones."""
    if not variables:
        return solution_variables(expression, context, count)
    symbols = _symbols_of(expression)
    return tuple(symbols.get(name, sp.Symbol(name)) for name in variables)


def _residual(expression: sp.Basic) -> sp.Basic:
    """What must be zero: a relation's difference, or a bare expression itself."""
    if isinstance(expression, Relational):
        return expression.lhs - expression.rhs
    return expression


# -- equations ---------------------------------------------------------------


def _equation(
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    bounds: tuple[sp.Basic, sp.Basic] | None,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...]:
    """`residual = 0` solved for `variable`, by whatever the precision allows.

    With bounds an identity is every value in them, and anything else is searched for
    numerically (Approximate). Otherwise an exact solution is tried first, and Mixed
    and Approximate then search for a real root over a widening interval: under
    Approximate, `SOLVE(ERF(x) + x = 1, x)` is `[x = 0.489116]`. A family of solutions
    that a solve `within` bounds doesn't list is left unsolved, unsearched.

    A solution written with a function the notation has no name for is no answer (see
    `solutions`), so under Approximate `SOLVE(ERF(x) = 0.3, x)` is searched for too.

    Reject only provably invalid candidates. Undefined or infinite values, zeros
    of original divisors (`_divides_by_zero`) and values that fail substitution
    (`_fails`) are excluded. With `real`, so are known non-real values (`_imaginary`).
    If nothing remains, the answer is "no solutions found".
    """
    if residual.is_zero or _cancels(residual, variable):
        if bounds is not None and bounds != (-sp.oo, sp.oo):
            return _everything_within(variable, bounds, context, constants)
        return (_equated(variable, constants.fresh(), context),)
    if bounds is not None:
        return _numeric(residual, variable, bounds[0], bounds[1], context)
    if residual.free_symbols and not residual.has(variable):
        # Whether it holds depends on the other variables only, so it is the condition
        # on them: `SOLVE(v = 2*u + 1, y)` isn't "no solutions".
        return _unsolved(residual, context)
    if _stepped(residual, variable):
        congruent = _congruence(residual, variable)
        if congruent is None:
            return _unsolved(residual, context)
        return _answers(variable, congruent, context)
    if not real and variable.is_extended_real is not True:
        circle = _on_circle(residual, variable)
        if circle is not None:
            radius, center = circle
            if radius.is_extended_negative:
                return ()
            if radius.is_extended_nonnegative:
                point = radius * UNIT_CIRCLE + center
                return (_equated(variable, point, context),)
    lambert = _lambert(residual, variable, divisors, real)
    if lambert is not None:
        return _answers(variable, lambert, context)
    found = None
    if residual.has(RealPower):
        found = inverted(sp.Eq(residual, 0, evaluate=False), variable, context.branch)
        if found is None:
            found = _on_real_branch(residual, variable)
    if found is None:
        found = _values(residual, variable, context.branch is not Branch.ANY)
    if found is None:
        split = _by_factors(residual, variable, context, divisors, constants, real)
        if split is not None:
            return split
    if (found is None or found.has(sp.ConditionSet)) and context.branch is Branch.ANY:
        found = _inverted_whatever(residual, variable) or found
    if found is None or found.has(sp.ConditionSet):
        split = _by_product(residual, variable, context, divisors, constants, real)
        if split is not None:
            return split
    if found is not None:
        polynomial = _polynomial(residual, variable) is not None

        def admissible(value: sp.Basic) -> bool:
            if _unbounded_side(value) or _divides_by_zero(divisors, variable, value):
                return False
            if real and _imaginary(value):
                return False
            return polynomial or not _fails(residual, variable, value)

        if not polynomial:
            families = _families_written(
                found, residual, variable, context, constants, divisors, real, admissible
            )
            if families is not None:
                return families
        if not polynomial and not isinstance(found, sp.FiniteSet) and residual.has(
            *_ARC_RANGES
        ):
            # The representatives of a family are guarded like a finite set: an
            # inverse trigonometric function takes back only angles in its range.
            members = None if _is_everything(found) else _members(found)
            if members is not None:
                found = sp.FiniteSet(*members)
        if (
            not polynomial
            and not isinstance(found, sp.FiniteSet)
            and not found.has(sp.ImageSet, sp.ConditionSet)
        ):
            # Finitely many candidates, some taken out where the equation is
            # undefined, are guarded each.
            members = _members(found)
            if members is not None:
                found = sp.FiniteSet(*members)
        if not polynomial and isinstance(found, sp.FiniteSet):
            guarded = [
                # A condition is already its guard.
                value
                if isinstance(value, sp.Piecewise)
                else _guarded(
                    residual,
                    variable,
                    value,
                    principal=context.branch is not Branch.ANY,
                    real=real,
                )
                for value in found.args
            ]
            found = sp.FiniteSet(
                *_points_merged([value for value in guarded if value is not None])
            )
        # Families not written whole are sampled near the origin, as Derive lists the
        # solutions of every periodic equation.
        sample = None
        if _WITHIN.get() is None and found.has(sp.ImageSet):
            sample = _sample(residual, variable)
        elif _WITHIN.get() is None and _one_period(found, residual, variable):
            # Sympy lists one period's solutions where the coefficient of the variable
            # is a parameter: `SIN(k*x) = 1/2` gives `pi/(6*k)` and `5*pi/(6*k)`.
            # They are members of the families the sample stands for.
            found = sp.FiniteSet(*_sample(residual, variable))
        entries = _entries(found, variable, context, constants, admissible, sample)
        if entries is not None and not any(_unnamed(entry) for entry in entries):
            return entries
    region = _WITHIN.get()
    if region is not None and found is not None and found.has(sp.ImageSet):
        # A family not listed in the bounds has members there that no search for a
        # root would all find.
        unlisted = _unsolved(residual, context)
        region.unlisted.extend(unlisted)
        region.periodic = True
        return unlisted
    if context.precision is not Precision.EXACT and region is None:
        # A solve within bounds leaves the equation unsolved for its caller to search
        # the bounds: the root the search here finds may lie outside them, where one
        # inside goes unseen.
        searched = _searched(residual, variable, context, real)
        if searched is not None:
            return searched
    return _unsolved(residual, context)



def _points_merged(values: list[sp.Basic]) -> list[sp.Basic]:
    """`values` without each candidate that holds only at isolated values of a parameter
    where another candidate holds with the same value, and with the value of each other
    such candidate written at its points.

    `x = v^(3/4)` offers `x^(4/3)` where `x >= 0`, and the cube roots of unity times it
    only where `x = 0`, where all are 0: the answer is the first alone. Both that the
    other candidate holds at the point and that the values there are equal are proved
    exactly; a candidate with a value different from all the others' is a solution of
    its own there, and stays.
    """
    kept = list(values)
    for value in values:
        points = _isolated_points(value)
        if points is None:
            continue
        (expression, condition), = value.args
        others = [other for other in kept if other is not value]
        if all(_given_by(others, expression, point) for point in points):
            kept.remove(value)
            continue
        if len(points) == 1:
            (point,) = points
            at = expression.xreplace(point)
            if not at.has(sp.nan, sp.zoo):
                kept[kept.index(value)] = sp.Piecewise((sp.simplify(at), condition))
    return kept


def _isolated_points(value: sp.Basic) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The values of the one real parameter where the candidate `value` holds, if it is
    `IF(p(x) = 0, ...)` for a polynomial `p` with exactly known roots; None otherwise."""
    if not isinstance(value, sp.Piecewise) or len(value.args) != 1:
        return None
    (_, condition), = value.args
    if not isinstance(condition, sp.Eq):
        return None
    difference = condition.lhs - condition.rhs
    if len(difference.free_symbols) != 1:
        return None
    (parameter,) = difference.free_symbols
    if parameter.is_real is not True:
        return None
    polynomial = _polynomial(difference, parameter)
    if polynomial is None or polynomial.degree() < 1:
        return None
    try:
        roots = sp.roots(polynomial)
    except Exception:
        return None
    if sum(roots.values()) != polynomial.degree():
        return None
    if any(root.is_real is None for root in roots):
        return None
    return [{parameter: root} for root in roots if root.is_real]


def _given_by(
    others: list[sp.Basic], expression: sp.Basic, point: dict[sp.Symbol, sp.Basic]
) -> bool:
    """Whether one of the candidates `others` is proved to hold at `point` with the value
    `expression` has there."""
    try:
        at = expression.xreplace(point)
        if at.has(sp.nan, sp.zoo):
            return False
        for other in others:
            if isinstance(other, sp.Piecewise):
                if len(other.args) != 1:
                    continue
                (other, condition), = other.args
                if condition.xreplace(point) is not sp.true:
                    continue
            there = other.xreplace(point)
            if there.has(sp.nan, sp.zoo):
                continue
            if sp.simplify(at - there) == 0:
                return True
    except Exception:
        return False
    return False

def _on_circle(
    residual: sp.Basic, variable: sp.Symbol
) -> tuple[sp.Basic, sp.Basic] | None:
    """The radius and center of the circle that `residual = 0` puts the complex
    `variable` z on, or None if it isn't one.

    That is an equation `ABS(a*z + b) = c` with `a`, `b` and `c` free of z and `a`
    nonzero: z is at distance `c/ABS(a)` from `-b/a`, so its solutions are `z =
    c/ABS(a)*unit_circle - b/a`. The equation may be written any way that is linear in
    the `ABS`, as `3*ABS(z) - 6 = 0`.
    """
    moduli = [part for part in residual.atoms(sp.Abs) if part.has(variable)]
    if len(moduli) != 1:
        return None
    marker = sp.Dummy()
    linear = residual.xreplace({moduli[0]: marker})
    if linear.has(variable):
        return None
    try:
        inside = sp.Poly(moduli[0].args[0], variable)
        polynomial = sp.Poly(linear, marker)
    except sp.PolynomialError:
        return None
    if inside.degree() != 1 or polynomial.degree() != 1:
        return None
    scale, shift = inside.all_coeffs()
    if scale.is_zero is not False:
        return None
    slope, offset = polynomial.all_coeffs()
    return sp.simplify(-offset / slope) / sp.Abs(scale), sp.simplify(-shift / scale)


def _on_real_branch(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The real solutions of an equation in odd roots of the variable, where Branch Real
    takes the real root of a negative number, or None if it isn't one.

    With `L` the least common multiple of the roots' orders, `x = u^L` for real `u`
    makes every root of `x` a power of `u`, so the equation is a polynomial in `u`:
    `x^(2/3) - 2*x^(1/3) - 35` is `u^2 - 2*u - 35`, whose roots 7 and -5 give 343 and
    -125.
    """
    powers = [
        part
        for part in residual.atoms(RealPower)
        if part.base == variable and part.exp.is_Rational
    ]
    if not powers:
        return None
    order = math.lcm(*(int(part.exp.q) for part in powers))
    root = sp.Dummy("u", real=True)
    written = residual.xreplace(
        {part: root ** int(part.exp * order) for part in powers}
    ).xreplace({variable: root**order})
    if written.has(variable):
        return None
    polynomial = _polynomial(sp.fraction(sp.together(written))[0], root)
    if polynomial is None or polynomial.degree() < 1:
        return None
    found = _values(polynomial.as_expr(), root)
    if not isinstance(found, sp.FiniteSet):
        return None
    values = [value for value in found.args if value.is_extended_real]
    if len(values) != sum(1 for value in found.args if not _imaginary(value)):
        return None
    return sp.FiniteSet(*(value**order for value in values))


# -- equations that Lambert W solves ---------------------------------------------------


@dataclass(frozen=True)
class _LambertForm:
    """An equation written as `y^power*#e^(slope*y^degree) = constant` in `y = x +
    shift`, for a positive integer `power`, a nonzero integer `degree` and a nonzero
    `slope` and `constant`, and the `points` where it holds besides, at which the
    polynomials multiplying its exponentials both vanish."""

    shift: sp.Basic
    power: int
    slope: sp.Basic
    degree: int
    constant: sp.Basic
    points: tuple[sp.Basic, ...]


# SymPy limitation, still in 1.15.0rc3: neither solver gives every solution of an
# equation that Lambert W solves. solveset has no method for one (its `_is_lambert` is
# never called; https://github.com/sympy/sympy/issues/12243 asks for one), and solve
# takes W on the branches 0 and -1 alone, and the principal root of a power alone, so it
# answers `x*exp(x) + 1` with nothing and `2**x - x**6` with three of its six families.
def _lambert(
    residual: sp.Basic,
    variable: sp.Symbol,
    divisors: tuple[sp.Basic, ...],
    real: bool,
) -> list[sp.Basic] | None:
    """The solutions of `residual = 0` where Lambert W solves it, or None.

    That is an equation that comes to `(x + c)^p*#e^(d*x) = k`, for a nonzero integer
    `p` and nonzero `d` and `k`, or to `(x + c)^p*#e^(d*(x + c)^n) = k` for a nonzero
    integer `n` (see `_lambert_form`). In `y = x + c` it is `y^q*#e^(r*y^n) = m` with
    `q` positive, which holds exactly where `y*#e^(r*y^n/q)` is one of the `q`th roots
    `s` of `m`. The `n`th power of that is `u*#e^(n*r*u/q) = s^n` in `u = y^n`, so
    `n*r*u/q` is `w = LAMBERTW(n*r*s^n/q, j)` for an integer `j`: for a nonzero `z`,
    `w*#e^w = z` holds exactly at the values of W at `z` on its branches (Corless et
    al., "On the Lambert W function", 1996). Of the `n`th roots of `u` the equation
    itself picks the one that solves it, `y = s*#e^(-r*u/q) = s*#e^(-w/n)`. Each such
    `y` is a solution: its `n`th power is `s^n*#e^(-w)`, which is `u` as `w*#e^w =
    n*r*s^n/q`, and so `y*#e^(r*y^n/q)` is `s`. So the solutions are exactly a family
    for each root `s`, written with the branch as the answer's arbitrary integer:
    `x*#e^x = -1` is `x = LAMBERTW(-1, @n1)`, `2^x = x^6` has six families, and
    `x*#e^(x^2) = 1` is `x = #e^(-LAMBERTW(2, @n1)/2)`. Where both polynomials of the
    equation vanish, it holds whatever its exponentials are, so `x^2*#e^x = x` has 0 as
    a solution besides.

    The real members of the families are listed beside them, though each is one of
    their members: W at a number on a branch named by an arbitrary integer is no number
    approX can give, while a real member is, so `x*#e^x = 1` is `x = LAMBERTW(1)` and
    `x = LAMBERTW(1, @n1)`, and approximated, `x = 0.5671432904` beside the family. A
    real `y` makes `y*#e^(r*y^n/q)` a real root of `m`, and W at a real `z` is real on
    branch 0 where `z >= -#e^(-1)`, on branch -1 where `-#e^(-1) <= z < 0`, and on no
    other. That is decided exactly, and a real member is written as the rational
    number it is, where that is proved (see `_lambert_rational`): `2^x = x^2` has 2
    and 4. Where the real members aren't decided, as where `c`, `d` or `k` isn't real,
    the families stand alone, and so they do where `z` has parameters: which members
    are real depends on them, and stating where is the business of a solve over the
    reals.

    Over the reals (`real`), and `within` bounds, the solutions are the real members
    alone, and where they aren't decided this gives None. Where `z` has parameters,
    both real branches are offered, for the solve over the reals to write each under
    the condition that it is real (see `_reality`), so `x*#e^x = a` has `LAMBERTW(a)`
    where `a >= -#e^(-1)`; within bounds such an equation gives None.

    A real `y` has the sign of `s`, and among the reals of one sign the `n`th power is
    one-to-one, for an even or a negative `n` too, so a real member is written as the
    `n`th root of `u` with that sign. `x^8*#e^(x^3) = 1/2` has three, one for the
    positive root `s` and two for the negative. For an `n` other than 1 they are decided
    only where `d` and `k` are numbers.
    """
    bounded = _WITHIN.get() is not None
    form = _lambert_form(residual, variable, divisors)
    if form is None:
        return None
    try:
        members = _lambert_members(form, conditional=real and not bounded)
    except Exception:
        members = None
    if real or bounded:
        if members is None:
            return None
        points = [value for value in form.points if not _imaginary(value)]
        return list(dict.fromkeys([*points, *members]))
    try:
        families = _lambert_families(form, variable)
    except Exception:
        return None
    return list(dict.fromkeys([*form.points, *(members or []), *families]))


def _lambert_families(form: _LambertForm, variable: sp.Symbol) -> list[sp.Basic]:
    """A family of solutions of `form` over the complexes for each root of its
    constant, written with the answer's arbitrary integer (see `_lambert`). Each
    argument of W is multiplied out, so that those of the families of one equation are
    written alike. Where `y` or `1/y` is a multiple of W, it is written so."""
    scale = form.degree * form.slope / form.power
    roots = _complex_roots(form.constant, form.power, form.degree)
    integer = _integer_of(variable)
    families = []
    for root, raised in roots:
        lambert = sp.LambertW(sp.expand(scale * raised, log=False), integer)
        if abs(form.degree) == 1:
            member = (lambert / scale) ** form.degree
        else:
            member = root * sp.exp(-lambert / form.degree)
        families.append(member - form.shift)
    return families


def _complex_roots(
    constant: sp.Basic, power: int, degree: int
) -> list[tuple[sp.Basic, sp.Basic]]:
    """The `power`th roots of the nonzero `constant`, each with its `degree`th power,
    which needs no multiplying out: the roots are one of them turned by fractions of a
    full turn. That one is the product of `b^(e/power)` for each factor `b^e` of the
    constant, so `a` for `a^2` and not `ABS(a)`. A number at a rational angle has the
    turned root of its modulus instead, so `#i` has the cube root `(SQRT(3) + #i)/2`."""
    factored = sp.factor(constant) if constant.free_symbols else constant
    number, rest = factored.as_independent(*constant.free_symbols, as_Add=False)
    start = _half_turns(number)
    if start is None:
        start = sp.S.Zero
    else:
        number = sp.Abs(number)
    factors = [factor.as_base_exp() for factor in (number, *sp.Mul.make_args(rest))]

    def turned(exponent: int, turn: int) -> sp.Basic:
        angle = sp.pi * (exponent * (start + 2 * turn) / power % 2)
        size = sp.Mul(*(base ** (own * exponent / power) for base, own in factors))
        return size * (sp.cos(angle) + sp.I * sp.sin(angle))

    return [(turned(1, turn), turned(degree, turn)) for turn in range(power)]


def _half_turns(number: sp.Basic) -> sp.Rational | None:
    """The angle of the nonzero `number` in the complex plane in half turns, where that is
    a rational number: 1 for a negative number and 1/2 for `#i`. None for any other."""
    sign = proved_sign(number)
    if sign is not None:
        return sp.Integer((1 - sign) // 2)
    turns = sp.arg(number) / sp.pi
    return turns if turns.is_Rational else None


def _lambert_members(form: _LambertForm, conditional: bool) -> list[sp.Basic] | None:
    """The real members of the families of `form`, or None where they aren't decided
    exactly (see `_lambert`). With `conditional`, for a solve over the reals without
    bounds, a member at an argument of W with parameters is offered on both real
    branches, for the condition under which it is real to be stated; otherwise there
    is none such. Where the exponential isn't of `y` itself they are decided only for
    a `slope` and a `constant` without parameters."""
    if form.degree != 1 and (form.slope.free_symbols or form.constant.free_symbols):
        return None
    if not (_real_valued(form.shift) and _real_valued(form.slope)):
        return None
    roots = _real_roots(form.constant, form.power)
    if roots is None:
        return None
    scale = form.degree * form.slope / form.power
    shift = form.shift if form.degree == 1 else sp.S.Zero
    members = []
    for value in roots:
        sign = 1 if form.degree == 1 else proved_sign(value)
        if sign is None:
            return None
        argument = sp.expand(scale * value**form.degree, log=False)
        if argument.free_symbols:
            if not conditional or any(
                symbol.is_extended_real is not True for symbol in argument.free_symbols
            ):
                return None
            branches = [(0, sp.LambertW(argument)), (-1, sp.LambertW(argument, -1))]
        else:
            branches = _real_branches(argument)
            if branches is None:
                return None
        for branch, lambert in branches:
            member = lambert / scale - shift
            if member.has(sp.LambertW) and not member.free_symbols:
                rational = _lambert_rational(argument, branch, scale, shift)
                if rational is not None:
                    member = rational
            if form.degree != 1:
                # This is `y^degree`, negative for a negative `y` and an odd degree.
                size = -member if sign < 0 and form.degree % 2 else member
                member = sign * size ** sp.Rational(1, form.degree) - form.shift
            members.append(member)
    return members


def _real_valued(value: sp.Basic) -> bool:
    """Whether `value` is real wherever it is defined, as `1/a` is (see `_reality`)."""
    return value.is_extended_real is True or _real_wherever(value, lambda zero: None)


def _real_roots(constant: sp.Basic, power: int) -> list[sp.Basic] | None:
    """The real `power`th roots of the nonzero `constant`, or None where they aren't
    decided: of a number, by its sign, none if it isn't real, and of a value real
    wherever it is defined, the value itself for a first power."""
    if constant.free_symbols:
        if power != 1 or not _real_valued(constant):
            return None
        return [constant]
    real = constant.is_extended_real
    if real is None:
        real = _real_number(constant)
    if real is None:
        return None
    if not real:
        return []
    sign = proved_sign(constant)
    if sign is None:
        return None
    if sign > 0:
        root = constant ** sp.Rational(1, power)
        return [root, -root] if power % 2 == 0 else [root]
    if power % 2 == 0:
        return []
    return [-((-constant) ** sp.Rational(1, power))]


# SymPy issue, still in 1.15.0rc3: `LambertW(z)` evaluates to -1 at `z = -exp(-1)` only
# where `z` is written so, and an unevaluated W there says it is not real:
# `LambertW(-(5 - 2*sqrt(6))*(sqrt(2) + sqrt(3))**2*exp(-1)).is_extended_real` is False.
def _real_branches(argument: sp.Basic) -> list[tuple[int, sp.Basic]] | None:
    """The branches on which W is real at the real number `argument`, each with its
    value there, or None where that isn't decided exactly: 0 where `argument >=
    -#e^(-1)`, and -1 too where it is also negative. At `-#e^(-1)` both are -1, given
    once, and written as the number."""
    edge = argument + sp.exp(-1)
    if vanishes(edge) is True:
        return [(0, sp.S.NegativeOne)]
    above = proved_sign(edge)
    if above is None:
        return None
    if above < 0:
        return []
    sign = proved_sign(argument)
    if sign is None:
        return None
    branches = [(0, sp.LambertW(argument))]
    if sign < 0:
        branches.append((-1, sp.LambertW(argument, -1)))
    return branches


#: The largest denominator of the rational number tried as a real solution written with
#: Lambert W (see `_lambert_rational`).
_LAMBERT_DENOMINATOR = 1000


def _lambert_rational(
    argument: sp.Basic, branch: int, scale: sp.Basic, shift: sp.Basic
) -> sp.Rational | None:
    """The rational number that the real solution `LAMBERTW(argument, branch)/scale -
    shift` is proved to be, for the branch 0 or -1, or None.

    Sympy writes some values of W at their numbers, as `-LN(2)` for `LAMBERTW(-LN(2)/2)`,
    but not `-2*LN(2)` for `LAMBERTW(-LN(2)/2, -1)`, which makes 4 a solution of `2^x =
    x^2`. The approximation of the solution picks the rational number tried, and that
    is proved exactly: a real `t = scale*(x + shift)` with `t*#e^t = argument` is W at
    `argument` on branch 0 where `t >= -1`, and on branch -1 where `t <= -1`, since
    `t*#e^t` increases above -1 and decreases below it.
    """
    try:
        approximation = sp.N(sp.LambertW(argument, branch) / scale - shift, _PROVING)
        if not isinstance(approximation, sp.Float):
            return None
        guess = sp.Rational(
            Fraction(str(approximation)).limit_denominator(_LAMBERT_DENOMINATOR)
        )
        exponent = scale * (guess + shift)
        if vanishes(exponent * sp.exp(exponent) - argument) is not True:
            return None
        edge = exponent + 1
        side = 0 if vanishes(edge) is True else proved_sign(edge)
    except Exception:
        return None
    if side is None or side > 0 and branch != 0 or side < 0 and branch != -1:
        return None
    return guess


def _lambert_form(
    residual: sp.Basic,
    variable: sp.Symbol,
    divisors: tuple[sp.Basic, ...],
) -> _LambertForm | None:
    """`residual = 0` as the equation `_lambert` solves, or None if it isn't one.

    An exponential of a negative power of `x` is one of a positive power of `v = 1/x`:
    `x^2*#e^(1/x) = 5` is `v^2*#e^(-v) = 1/5`. The equation is undefined at `x = 0`, and
    `v = 0` is no `x`.
    """
    if not _lambert_shaped(residual, variable):
        return None
    form = _polynomial_lambert_form(residual, variable, divisors)
    if form is not None:
        return form
    reciprocal = {variable: 1 / variable}
    form = _polynomial_lambert_form(
        residual.xreplace(reciprocal),
        variable,
        tuple(_named_as(divisor, variable).xreplace(reciprocal) for divisor in divisors),
    )
    if form is None or form.shift != 0:
        return None
    return _LambertForm(
        form.shift,
        form.power,
        -form.slope,
        -form.degree,
        1 / form.constant,
        tuple(1 / value for value in form.points if vanishes(value) is not True),
    )


def _polynomial_lambert_form(
    residual: sp.Basic,
    variable: sp.Symbol,
    divisors: tuple[sp.Basic, ...],
) -> _LambertForm | None:
    """`_lambert_form` for an equation whose exponents are polynomials in `x`.

    Its numerator, multiplied out, must be a sum of terms each a power of `x` times
    exponentials and factors free of `x`, of two kinds by the part of their exponents
    in `x` (see `_exponential_classes`): `P*#e^(u + v) + Q*#e^u` for polynomials `P`
    and `Q`, which is zero where `P*#e^v = -Q`. There `v` must be `d*x`, or `d*(x +
    c)^n` and a constant for a positive integer `n`, and `-Q/P` must be `a*(x + c)^p`.
    Then the equation is that power times `a` equated to `#e^v`, except where `P` and
    `Q` both vanish, where it holds besides, and the identity `Q + a*(x + c)^p*P = 0` is
    checked exactly. Everything the equation divides by, its denominator and its
    `divisors`, must vanish at no solution (see `_poles_avoided`), and the slope `d`
    and the constant `k` must not be zero, which for a value with a parameter is taken
    to hold generically, as solving `#e^y = x` takes it.
    """
    try:
        numerator, denominator = sp.fraction(sp.together(residual))
        classes = _exponential_classes(sp.expand(numerator), variable)
        if classes is None or len(classes) != 2:
            return None
        (upper_part, upper), (lower_part, lower) = classes
        difference = sp.Poly(sp.expand(upper_part - lower_part), variable)
        degree = difference.degree()
        if degree < 1:
            return None
        slope = difference.LC()
        found = _linear_power(sp.cancel(-lower / upper), variable)
        if found is None:
            return None
        scale, shift, exponent = found
        identity = sp.cancel(lower + scale * (variable + shift) ** exponent * upper)
        if sp.expand(identity) != 0:
            return None
        # The part of the exponents free of `x` is in `upper` and `lower`, so this
        # vanishes at `x = 0`, as their difference does.
        offset = slope * shift**degree
        if degree != 1 and not _same_exponent(
            difference.as_expr(), slope * (variable + shift) ** degree - offset, variable
        ):
            return None
        if exponent > 0:
            power, rate, constant = exponent, -slope, sp.exp(-offset) / scale
        else:
            power, rate, constant = -exponent, slope, scale * sp.exp(offset)
        if not (_nonzero(slope) and _nonzero(constant)):
            return None
        divided = [
            sp.fraction(sp.together(_named_as(divisor, variable)))[0]
            for divisor in divisors
        ]
        if not all(
            _poles_avoided(part, variable, shift, numerator)
            for part in [denominator, *divided]
        ):
            return None
        points = _lambert_points(upper, lower, variable, denominator, divisors)
    except Exception:
        return None
    if points is None:
        return None
    return _LambertForm(shift, power, rate, degree, constant, tuple(points))


def _lambert_shaped(residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `residual` has `variable` in exponents of exponentials, and elsewhere only
    in powers of it to integers: in no other function, in no root and in no base of a
    power to an exponent in it."""
    exponential = False
    for call in residual.atoms(sp.Function):
        if call.has(variable):
            if not isinstance(call, sp.exp):
                return False
            exponential = True
    for power in residual.atoms(sp.Pow):
        if power.base.has(variable) and not power.exp.is_Integer:
            return False
        if power.exp.has(variable):
            exponential = True
    return exponential


def _exponential_classes(
    expression: sp.Basic, variable: sp.Symbol
) -> list[tuple[sp.Basic, sp.Basic]] | None:
    """The terms of `expression`, a sum, gathered by the part of their exponents in
    `variable`: that part and the polynomial in `variable` multiplying it, for each
    part with a polynomial that isn't zero. Each term must be a power of the variable
    times exponentials with exponents polynomial in it and factors free of it, where a
    power `a^u` of a positive number or a parameter is `#e^(u*LN(a))`. Two parts are one
    where their difference is proved zero, as that of `x*LN(4)` and `2*x*LN(2)`. None
    for any other expression."""
    classes: list[list[sp.Basic]] = []
    for term in sp.Add.make_args(expression):
        coefficient, exponent = sp.S.One, sp.S.Zero
        for factor in sp.Mul.make_args(term):
            if not factor.has(variable):
                coefficient *= factor
            elif isinstance(factor, sp.exp):
                exponent += factor.args[0]
            elif factor.is_Pow and not factor.base.has(variable):
                base = factor.base
                if base.is_positive is not True and base.is_number:
                    return None
                exponent += factor.exp * sp.log(base)
            elif factor == variable or (
                factor.is_Pow
                and factor.base == variable
                and factor.exp.is_Integer
                and factor.exp > 0
            ):
                coefficient *= factor
            else:
                return None
        polynomial = _polynomial(sp.expand(exponent), variable)
        if polynomial is None:
            return None
        fixed = polynomial.coeff_monomial(1)
        moving = sp.expand(polynomial.as_expr() - fixed)
        coefficient *= sp.exp(fixed)
        for each in classes:
            if _same_exponent(each[0], moving, variable):
                each[1] += coefficient
                break
        else:
            classes.append([moving, coefficient])
    kept = []
    for moving, coefficient in classes:
        total = sp.expand(coefficient)
        if total != 0:
            if _polynomial(total, variable) is None:
                return None
            kept.append((moving, total))
    return kept


def _same_exponent(one: sp.Basic, other: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether the polynomials `one` and `other` in `variable` are proved equal, each of
    their coefficients."""
    difference = sp.expand(one - other)
    if difference == 0:
        return True
    polynomial = _polynomial(difference, variable)
    return polynomial is not None and all(
        vanishes(coefficient) is True for coefficient in polynomial.coeffs()
    )


def _linear_power(
    ratio: sp.Basic, variable: sp.Symbol
) -> tuple[sp.Basic, sp.Basic, int] | None:
    """`(a, c, p)` with `ratio`, a rational function of `variable`, equal to `a*(x +
    c)^p` for a nonzero integer `p`, or None if it isn't such a power."""
    scale, shift, exponent = sp.S.One, None, 0
    for part, sign in zip(sp.fraction(ratio), (1, -1)):
        coefficient, factors = sp.factor_list(part, variable)
        scale *= coefficient**sign
        for factor, multiplicity in factors:
            polynomial = sp.Poly(factor, variable)
            if polynomial.degree() == 0:
                scale *= factor ** (sign * multiplicity)
                continue
            if polynomial.degree() != 1:
                return None
            leading, trailing = polynomial.all_coeffs()
            scale *= leading ** (sign * multiplicity)
            root = trailing / leading
            if shift is not None and sp.expand(sp.cancel(root - shift)) != 0:
                return None
            shift = root
            exponent += sign * multiplicity
    if shift is None or exponent == 0:
        return None
    return scale, shift, exponent


def _nonzero(value: sp.Basic) -> bool:
    """Whether `value` isn't zero: a number proved so, or a value with parameters not
    proved zero for all of them, which is taken generically to be nonzero."""
    if value.free_symbols:
        return vanishes(value) is not True
    return vanishes(value) is False


def _named_as(divisor: sp.Basic, variable: sp.Symbol) -> sp.Basic:
    """`divisor` with its variable of the name of `variable` replaced by it, which
    identifies it across Simplify."""
    return divisor.xreplace(
        {
            symbol: variable
            for symbol in divisor.free_symbols
            if getattr(symbol, "name", None) == variable.name
        }
    )


def _poles_avoided(
    expression: sp.Basic, variable: sp.Symbol, shift: sp.Basic, numerator: sp.Basic
) -> bool:
    """Whether `expression`, a product of exponentials, factors free of `variable` and
    powers of polynomials in it to integers, vanishes at no solution of the equation
    with `numerator`. A zero at `-shift` is none, since no member of a family is there
    (W is not zero at a nonzero argument); any other zero is found exactly, and the
    numerator proved not zero there (see `_proved_nonzero`)."""
    for factor in sp.Mul.make_args(expression):
        if not factor.has(variable) or isinstance(factor, sp.exp):
            continue
        base, exponent = factor.as_base_exp()
        if not base.has(variable):
            continue
        if not exponent.is_Integer:
            return False
        polynomial = _polynomial(base, variable)
        if polynomial is None or polynomial.degree() < 1:
            return False
        if not sp.cancel(base / (variable + shift) ** polynomial.degree()).has(variable):
            continue
        zeros = _values(base, variable)
        if not isinstance(zeros, sp.FiniteSet):
            return False
        for zero in zeros.args:
            if vanishes(zero + shift) is True:
                continue
            if not _proved_nonzero(numerator.xreplace({variable: zero})):
                return False
    return True


def _proved_nonzero(value: sp.Basic) -> bool:
    """Whether `value` is proved not zero: a number by an enclosure of its real or
    imaginary part, and a value with parameters where it is zero for none of their
    values (see `vanishes`)."""
    if value.free_symbols:
        return vanishes(value) is False
    if proved_sign(value) is not None:
        return True
    real, imaginary = sp.expand_complex(value).as_real_imag()
    return proved_sign(real) is not None or proved_sign(imaginary) is not None


def _lambert_points(
    upper: sp.Basic,
    lower: sp.Basic,
    variable: sp.Symbol,
    denominator: sp.Basic,
    divisors: tuple[sp.Basic, ...],
) -> list[sp.Basic] | None:
    """The values of `variable` at which the polynomials `upper` and `lower` both
    vanish, less those proved to zero the equation's `denominator` or one of its
    `divisors`, as any candidate is; None where they aren't all found."""
    common = sp.gcd(sp.Poly(upper, variable), sp.Poly(lower, variable))
    if common.degree() < 1:
        return []
    found = _values(common.as_expr(), variable)
    if not isinstance(found, sp.FiniteSet):
        return None
    return [
        value
        for value in found.args
        if vanishes(denominator.xreplace({variable: value})) is not True
        and not _divides_by_zero(divisors, variable, value)
    ]


#: Functions constant on intervals of their argument.
_STEPS = (sp.floor, sp.ceiling, Modulo)


def _stepped(residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether the variable is inside `FLOOR`, `CEILING`, `ROUND`, `MOD` or `MODS`.

    Such an equation holds on infinitely many intervals or points, of which a solver
    finds one at best (`MOD(2*x + 3, 5) = 4` at `x = 1/2`), so it is left unsolved.
    """
    return any(part.has(variable) for part in residual.atoms(*_STEPS))


def _congruence(residual: sp.Basic, variable: sp.Symbol) -> list[sp.Basic] | None:
    """The solutions Derive gives of `MOD(a*x + b, m) = r` (and of what reduces to it,
    `c*MOD(...) + d = 0`), with `m` a positive number and `a`, `b`, `r` free of `x`:
    `a*x + b` is `r`, `r + m` or `r - m`, after `b` is reduced modulo `m` when it is a
    number. `SOLUTIONS(MOD(8*77 + z, 31) + 65 = 65, z)` is `[4, -27, -58]`. The
    equation holds on infinitely many points; these are the representatives Derive
    lists, each verified. An empty list if `r` is outside `[0, m)`; None for any other
    equation in a step function, which is left unsolved."""
    calls = [call for call in residual.atoms(*_STEPS) if call.has(variable)]
    if len(calls) != 1 or not isinstance(calls[0], Modulo):
        return None
    (call,) = calls
    inside, modulus = call.args
    if modulus.has(variable) or not (modulus.is_number and modulus.is_positive):
        return None
    marker = sp.Dummy("m")
    replaced = residual.xreplace({call: marker})
    if replaced.has(variable):
        return None
    try:
        linear = sp.Poly(replaced, marker)
        polynomial = sp.Poly(inside, variable)
    except sp.PolynomialError:
        return None
    if linear.degree() != 1 or polynomial.degree() != 1:
        return None
    slope, intercept = polynomial.all_coeffs()
    scale, rest = linear.all_coeffs()
    remainder = -rest / scale
    if not remainder.is_number or slope.has(variable) or intercept.has(variable):
        return None
    if remainder.is_negative or (remainder - modulus).is_nonnegative:
        return []
    if not (remainder.is_nonnegative and (remainder - modulus).is_negative):
        return None
    if intercept.is_Rational and modulus.is_Rational:
        intercept = intercept - modulus * sp.floor(intercept / modulus)
    values = [
        sp.simplify((remainder + shift - intercept) / slope)
        for shift in (sp.S.Zero, modulus, -modulus)
    ]
    return [value for value in values if _satisfies(residual, variable, value)]


def _by_factors(
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...] | None:
    """A polynomial whose roots aren't all found, solved factor by factor, or None if
    it doesn't factor.

    A factor without found roots stays as its equation among the solutions of the
    others: `SOLVE((z - 1)*(z^5 + z + 3) = 0, z)` is `[z = 1, z^5 + z + 3 = 0]`.
    """
    if _polynomial(residual, variable) is None:
        return None
    try:
        _, factors = sp.factor_list(residual)
    except Exception:
        return None
    parts = [factor for factor, _ in factors if factor.has(variable)]
    if len(parts) < 2:
        return None
    answers: list[sp.Basic] = []
    for part in parts:
        for answer in _equation(part, variable, context, None, divisors, constants, real):
            if answer not in answers:
                answers.append(answer)
    return tuple(answers)


def _by_product(
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    divisors: tuple[sp.Basic, ...],
    constants: _Constants,
    real: bool,
) -> tuple[sp.Basic, ...] | None:
    """A product with a power of the variable to a symbolic exponent, solved factor by
    factor, or None if it isn't one.

    Whether such a power vanishes depends on the sign of its exponent, so it stays as
    its equation among the solutions of the other factors: the derivative of
    `t^k*(1 - t)^(n - k)` is zero where `k = n*t`, and where `t^(k - 1) = 0` or `(1 -
    t)^(n - k - 1) = 0`, solved for k as well as for t.
    """
    try:
        numerator = sp.fraction(sp.together(residual))[0]
    except Exception:
        return None
    factors = [factor for factor in sp.Mul.make_args(numerator) if factor.has(variable)]
    symbolic = [
        factor
        for factor in factors
        if factor.is_Pow
        and (
            not factor.exp.has(variable)
            and not factor.exp.is_number
            and factor.base.has(variable)
            # A power of a parameter to an exponent in the variable, `t^(k - 1)` solved
            # for k, vanishes only where its base does, and only for some exponents.
            or not factor.base.has(variable)
            and not factor.base.is_number
        )
    ]
    if len(factors) < 2 or not symbolic:
        return None
    answers: list[sp.Basic] = []
    for factor in factors:
        if factor in symbolic:
            found = _unsolved(factor, context)
        else:
            found = _equation(factor, variable, context, None, divisors, constants, real)
        if any(_is_identity(entry, variable, constants) for entry in found):
            return found
        for answer in found:
            if answer not in answers:
                answers.append(answer)
    return tuple(answers)


def _values(
    residual: sp.Basic, variable: sp.Symbol, principal: bool = True
) -> sp.Set | None:
    """Every value of `variable` that makes `residual` vanish, or None if unknown.
    `principal` is whether a root is the principal one (see `_guarded`).

    Polynomials go to `roots` rather than `solveset`, as in the original: it gives
    radicals rather than naming roots by their polynomial, and collapses
    multiplicities. `trig` gives Viete's form in the casus irreducibilis, so `x^3 - 3*x
    + 1` yields the original's `2*COS(2*pi/9)` and companions; a rational cubic with
    one real root gets its radicals from `_cardano_roots`. A sine or cosine in a root is
    at an angle of at most `pi/4`, as a typed one is (see `within_an_octant`): the
    third root of that cubic is `2*SIN(pi/18)`, as Derive 6 writes it, not
    `2*COS(4*pi/9)`.
    """
    polynomial = _polynomial(residual, variable)
    if polynomial is not None:
        if polynomial.degree() < 1:
            return sp.S.EmptySet if not polynomial.is_zero else sp.S.Complexes
        found = (
            _binomial_roots(polynomial)
            or _factored_by_formulas(polynomial)
            or sp.roots(polynomial, trig=True)
        )
        if not found or sum(found.values()) != polynomial.degree():
            return None
        return sp.FiniteSet(*(_within_octants(root) for root in found))
    if variable.is_real and _has_absolute(residual, variable):
        return _over_reals(residual, variable)
    if _roots_unwritten_in_root(residual, variable):
        return None
    standing = {
        part: sp.Dummy(nonnegative=True)
        for part in residual.atoms(sp.Abs)
        if not part.has(variable)
    }
    if standing:
        # SymPy issue, still in 1.15.0rc3: solveset over the complexes refuses any Abs,
        # even of a parameter, which is just a nonnegative constant to it: `x**2 - Abs(a)`
        # raises "Absolute values cannot be inverted". Reported as
        # https://github.com/sympy/sympy/issues/28213.
        found = _values(residual.xreplace(standing), variable, principal)
        if found is None:
            return None
        return found.xreplace({dummy: part for part, dummy in standing.items()})
    quotient = _logarithm_quotient(residual, variable)
    if quotient is not None:
        return quotient
    try:
        found = sp.solveset(residual, variable, sp.S.Complexes)
    except Exception:
        return None
    if _is_everything(found):
        # Inverting a function can discard its sheet. Exponentiating
        # LN(x^2) = 2*LN(x) or cubing principal(x, 1/3) = real(x, 1/3)
        # gives an identity, but the original equations fail at -1.
        # Require a proof in the original coordinates.
        if _residual_form(residual, Context(), (variable,)) != 0:
            return None
    if found.has(sp.ConditionSet):
        found = _without_impossible_poles(found)
    if found.has(sp.ConditionSet):
        found = _candidates_checked(found, residual, variable, principal)
    if found.has(sp.ConditionSet):
        found = _through_kernels(found, variable)
    if found.has(sp.ConditionSet):
        rewritten = _exponential(residual, variable)
        if rewritten is not None:
            found = rewritten
    if isinstance(found, sp.ConditionSet):
        return _between_arcs(residual, variable) or _inverted(residual, variable)
    return found


# SymPy limitation, still in 1.15.0rc3: solveset combines `a*log(f) - a*log(g)` into the
# log of `(f/g)**a`, so that `2*log(3 - x) - 2*log(x + 3) + 5*y` offers the roots of the
# square of `(3 - x)/(x + 3)`, one of them no solution, and an irrational `a` sends it into
# factoring a polynomial of huge degree, which takes minutes.
def _logarithm_quotient(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The solutions of `k*LN(f) - k*LN(g) + r = 0`, with `f` and `g` polynomials in the
    variable and `k` and `r` free of it, or None if the equation is not of that form.

    With `w = -r/k` real, the equation holds exactly where `f = #e^w*g` and `g` is not
    zero. Where `f/g` is a positive number, `f` and `g` have the same argument, as
    principal arguments in `(-pi, pi]` that differ by a multiple of `2*pi` are equal, so
    `LN(f) - LN(g)` is `LN(f/g)`, which is `w`, for complex values as for real ones.
    `LN(c - y) - LN(y + c) = w` is `y = c*(1 - #e^w)/(1 + #e^w)`.
    """
    if not residual.has(sp.log):
        return None
    logarithms: dict[sp.Basic, sp.Basic] = {}
    rest = sp.S.Zero
    for term in sp.Add.make_args(sp.expand_mul(residual)):
        coefficient, dependent = term.as_independent(variable, as_Add=False)
        if dependent == 1:
            rest += term
        elif isinstance(dependent, sp.log):
            (argument,) = dependent.args
            logarithms[argument] = logarithms.get(argument, sp.S.Zero) + coefficient
        else:
            return None
    if len(logarithms) != 2:
        return None
    (first, scale), (second, other) = logarithms.items()
    if sp.expand(scale + other) != 0:
        return None
    polynomials = [_polynomial(first, variable), _polynomial(second, variable)]
    if None in polynomials:
        return None
    exponent = sp.expand(-rest / scale)
    if exponent.is_extended_real is not True:
        return None
    if exponent.could_extract_minus_sign():
        # `LN(g) - LN(f) = -w` instead, so the roots are written in `#e^x`, not
        # `#e^(-x)`.
        first, second, exponent = second, first, -exponent
    # The roots are found in terms of a stand-in for `#e^w`, which keeps the polynomial
    # solver from factoring them as functions of `w`.
    quotient = sp.Dummy("q", positive=True)
    found = _values(first - quotient * second, variable)
    if not isinstance(found, sp.FiniteSet):
        return None
    values = [value.xreplace({quotient: sp.exp(exponent)}) for value in found.args]
    # A root whose denominator `#e^w` makes zero is none: `LN(y + 1) = LN(y - 1)`.
    return sp.FiniteSet(
        *(
            value
            for value in values
            if not value.has(sp.zoo, sp.nan, sp.oo)
            and not sp.simplify(second.xreplace({variable: value})).is_zero
        )
    )


# SymPy limitation, still in 1.15.0rc3: solveset leaves the zeros of `factorial(k)`, which
# has none, as an undecided ConditionSet: `(k - n*t)/factorial(k)` gives
# `Complement({n*t}, ConditionSet(k, Eq(factorial(k), 0)))`.
def _without_impossible_poles(found: sp.Set) -> sp.Set:
    """`found` with each set of the zeros of a function that has none taken as empty:
    solveset takes out of `(k - n*t)/k!` the values where `k! = 0`, which none is."""

    def empty(conditions: sp.ConditionSet) -> sp.Basic:
        condition = conditions.condition
        if (
            isinstance(condition, sp.Eq)
            and condition.rhs == 0
            and _never_zero(condition.lhs)
        ):
            return sp.S.EmptySet
        return conditions

    try:
        return found.replace(lambda e: isinstance(e, sp.ConditionSet), empty)
    except Exception:
        return found


# SymPy issue, still in 1.15.0rc3: solveset of `7*p**(17/10) - 225000*p**(2/5) - 2625000`
# names the roots by CRootOf and refines them numerically, which takes minutes. The slow
# refinement of complex roots is https://github.com/sympy/sympy/issues/28486.
def _roots_unwritten_in_root(residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `residual` is a polynomial in a root of `variable` with roots that have
    no radical form.

    Solveset would name them by their polynomial and then refine each numerically,
    which for `7*p^(17/10) - 225000*p^(2/5) - 2625000` takes minutes; the equation is
    left unsolved instead, as a polynomial with such roots is.
    """
    exponents = {
        part.exp
        for part in residual.atoms(sp.Pow)
        if part.base == variable and part.exp.is_Rational
    }
    if not exponents or all(exponent.is_Integer for exponent in exponents):
        return False
    root = sp.Dummy()
    order = math.lcm(*(int(exponent.q) for exponent in exponents))
    expanded = sp.expand(sp.fraction(sp.together(residual))[0])
    powers = {
        part: root ** (part.exp * order)
        for part in expanded.atoms(sp.Pow)
        if part.base == variable
    }
    written = expanded.xreplace(powers).xreplace({variable: root**order})
    try:
        polynomial = sp.Poly(written, root)
        if polynomial.degree() < 5 or polynomial.free_symbols - {root}:
            return False
        found = sp.roots(polynomial)
    except Exception:
        return False
    return sum(found.values()) != polynomial.degree()


# SymPy limitation, still in 1.15.0rc3: solveset leaves finitely many candidates in an
# undecided ConditionSet, non-solutions among them: `x**(2/3) - 2*x**(1/3) - 35` offers
# -125, which the principal cube root doesn't satisfy.
def _candidates_checked(
    found: sp.Set, residual: sp.Basic, variable: sp.Symbol, principal: bool = True
) -> sp.Set:
    """`found` with each condition set over finitely many candidates decided, where
    each candidate is proved a solution or not one by substituting it.

    For `x^(2/3) - 2*x^(1/3) - 35 = 0` solveset offers -125 under a condition, from
    the quadratic in `x^(1/3)`, which the principal cube root of -125 doesn't meet.
    A candidate undecided either way leaves the condition set as it is. `principal`
    is whether a root is the principal one (see `_guarded`).
    """

    def decided(part: sp.Set) -> sp.Set:
        if isinstance(part, sp.Complement):
            # The values where the equation is undefined, taken out of the candidates.
            return sp.Complement(decided(part.args[0]), part.args[1])
        if not isinstance(part, sp.ConditionSet):
            return part
        if not isinstance(part.base_set, sp.FiniteSet):
            return part
        kept = []
        for value in part.base_set.args:
            vanishes = _vanishes_at(residual, variable, value)
            if vanishes is None:
                signed = _sign_guard(residual, variable, sp.factor(value))
                if signed is sp.S.EmptySet:
                    continue
                if signed is not None:
                    kept.append(signed)
                    continue
                isolated = _isolated_root_guard(
                    residual, variable, sp.factor(value), principal
                )
                if isolated is sp.S.EmptySet:
                    continue
                if isolated is not None:
                    kept.append(isolated)
                    continue
                # A candidate that is a solution for some values of a single parameter
                # is kept under that condition: `SQRT(v) + t = 24` gives `(t - 24)^2`
                # where `t <= 24`.
                guarded = _guarded(
                    residual, variable, sp.factor(value), signs=False, principal=principal
                )
                if isinstance(guarded, sp.Piecewise):
                    kept.append(guarded)
                    continue
                return part
            if vanishes:
                kept.append(value)
        return sp.FiniteSet(*kept)

    if isinstance(found, sp.Union):
        return sp.Union(*(decided(part) for part in found.args))
    return decided(found)


# SymPy limitation, still in 1.15.0rc3: solveset over the complexes gives up
# (ConditionSet) on a power of a sine, `sin(x)**2 + 1` and so `(sin(x)**2 + 1)**2`, though
# it solves `sin(x) - I` and `sin(x) + I`.
def _through_kernels(found: sp.Set, variable: sp.Symbol) -> sp.Set:
    """`found` with each condition set over the complexes solved through a kernel, where
    its equation is a polynomial in one function of the variable, as `(SIN(x)^2 + 1)^2`
    is in `SIN(x)`: the polynomial's roots `r` are found, then `SIN(x) = r` is solved
    for each. A condition set not solved that way is left as it is.
    """

    def solved(part: sp.Set) -> sp.Set:
        if not isinstance(part, sp.ConditionSet) or part.base_set != sp.S.Complexes:
            return part
        condition = part.condition
        if not isinstance(condition, sp.Equality):
            return part
        residual = (condition.lhs - condition.rhs).xreplace({part.sym: variable})
        return _kernel_solved(residual, variable) or part

    if isinstance(found, sp.Union):
        return sp.Union(*(solved(part) for part in found.args))
    return solved(found)


def _kernel_solved(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The solutions of `residual = 0` as a polynomial in a function of `variable`, as in
    `_through_kernels`, or None."""
    kernels = {part for part in residual.atoms(sp.Function) if part.has(variable)}
    unknown = sp.Dummy("u")
    for kernel in sorted(kernels, key=sp.count_ops):
        written = residual.xreplace({kernel: unknown})
        if written.has(variable):
            continue
        polynomial = _polynomial(written, unknown)
        if polynomial is None or polynomial.degree() < 1:
            continue
        values = _values(written, unknown)
        if not isinstance(values, sp.FiniteSet):
            continue
        pieces = []
        for value in values.args:
            try:
                piece = sp.solveset(kernel - value, variable, sp.S.Complexes)
            except Exception:
                return None
            if piece.has(sp.ConditionSet):
                return None
            pieces.append(piece)
        return sp.Union(*pieces)
    return None


#: The inverse trigonometric functions an equation between two of them may use, with
#: the range of each over nonnegative and over negative real arguments.
_ARCS = {
    sp.asin: ((0, sp.pi / 2), (-sp.pi / 2, 0)),
    sp.atan: ((0, sp.pi / 2), (-sp.pi / 2, 0)),
    sp.acot: ((0, sp.pi / 2), (-sp.pi / 2, 0)),
    sp.acos: ((0, sp.pi / 2), (sp.pi / 2, sp.pi)),
}


# SymPy limitation, still in 1.15.0rc3: solveset gives up (ConditionSet) on `asin(x) -
# atan(x)`, whose only solution is 0.
def _between_arcs(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The real solutions of an equation between two inverse trigonometric functions of
    the variable, like `ASIN(x) = ATAN(x)`, or None.

    Taking the tangent of both sides leaves an algebraic equation, whose real roots
    are the candidates. Equal tangents make the two sides differ by a multiple of
    `pi`, and a candidate is a solution if that multiple is zero: the ranges of the two
    functions, read off the signs of their arguments, are within `pi` of each other.
    A candidate that can't be decided either way leaves the equation unsolved.
    """
    terms = sp.Add.make_args(residual)
    if len(terms) != 2:
        return None
    sides = []
    for term in terms:
        coefficient, arc = term.as_coeff_Mul()
        if coefficient not in (1, -1) or type(arc) not in _ARCS:
            return None
        sides.append(arc)
    if terms[0].as_coeff_Mul()[0] == terms[1].as_coeff_Mul()[0]:
        return None
    left, right = sides
    if left.args[0].has(*_ARCS) or right.args[0].has(*_ARCS):
        return None
    try:
        tangents = sp.fraction(sp.together(sp.tan(left) - sp.tan(right)))[0]
        candidates = sp.solveset(tangents, variable, sp.S.Reals)
    except Exception:
        return None
    if not isinstance(candidates, sp.FiniteSet):
        return None
    kept = []
    for value in candidates.args:
        holds = _arcs_agree(left, right, variable, value)
        if holds is None:
            return None
        if holds:
            kept.append(value)
    return sp.FiniteSet(*kept)


def _arcs_agree(
    left: sp.Basic, right: sp.Basic, variable: sp.Symbol, value: sp.Basic
) -> bool | None:
    """Whether two inverse trigonometric functions are equal at `value`, a real root of
    the equation between their tangents, as in `_between_arcs`, or None if undecided."""
    if _satisfies(left - right, variable, value):
        return True
    if _fails(left - right, variable, value):
        return False
    ranges = []
    for arc in (left, right):
        argument = sp.simplify(arc.args[0].subs(variable, value))
        if argument.is_extended_real is not True:
            return None
        if type(arc) in (sp.asin, sp.acos) and (sp.Abs(argument) - 1).is_positive:
            return None
        sign = argument.is_nonnegative
        if sign is None:
            return None
        ranges.append(_ARCS[type(arc)][0 if sign else 1])
        tangent = sp.simplify(sp.tan(arc.func(argument)))
        if tangent.is_finite is not True:
            return None
    tangents = sp.tan(left) - sp.tan(right)
    if sp.simplify(tangents.subs(variable, value)).is_zero is not True:
        return None
    (low, high), (other_low, other_high) = ranges
    # The difference lies in `[low - other_high, high - other_low]`; a multiple of `pi`
    # in there other than zero would need a side at an end where its tangent is
    # infinite.
    if high - other_low <= sp.pi and other_high - low <= sp.pi:
        return True
    return None


def _vanishes_at(
    residual: sp.Basic, variable: sp.Symbol, value: sp.Basic
) -> bool | None:
    """Whether `residual` is proved zero (True) or nonzero (False) at `value`, or None.

    A number is also split into its real and imaginary parts, which decides sums of
    roots of unity: at -125, `x^(2/3) - 2*x^(1/3) - 35` is `-105/2 + 15*SQRT(3)*#i/2`.
    """
    if _satisfies(residual, variable, value):
        return True
    if _fails(residual, variable, value):
        return False
    try:
        left = residual.xreplace({variable: value})
        if left.free_symbols:
            return None
        return sp.expand_complex(left).is_zero
    except Exception:
        return None


def _has_absolute(residual: sp.Basic, variable: sp.Symbol) -> bool:
    return any(part.has(variable) for part in residual.atoms(sp.Abs))


def _over_reals(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The real solutions of an equation in `ABS`, or None.

    `solveset` over the reals splits the equation by the signs of the `ABS` arguments.
    Over the complexes `ABS(x) = 3` is a circle, so this is only for real variables.
    The answer can be a range: `ABS(x) = x` holds for `x >= 0`.
    """
    found = inverted(sp.Eq(residual, 0, evaluate=False), variable, Branch.PRINCIPAL)
    if found is not None:
        return found
    try:
        found = sp.solveset(residual, variable, sp.S.Reals)
    except Exception:
        found = None
    if found is None or found.has(sp.ConditionSet, sp.Intersection):
        return _sign_by_sign(residual, variable) or None
    return found


# SymPy limitation, still in 1.15.0rc3: solveset over the reals leaves an undecided
# Intersection of two Cardano roots with `Interval(0, 1)` for `Max(2 - x**2, x) - Max(-x,
# x**3/9)`, whose solutions are -1 and 3. Covered by
# https://github.com/sympy/sympy/issues/26299.
def _sign_by_sign(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The real solutions of an equation in the `ABS` of rational polynomials, found
    between consecutive real roots of the arguments, or None.

    `solveset` resolves one `ABS` at a time and gives up on `MAX(2 - x^2, x) =
    MAX(-x, x^3/9)`, which has three. Between two roots every argument has a fixed sign,
    read at a rational point, so the equation there is free of `ABS`; a solution of it
    counts if it is real and provably inside. The roots themselves are substituted.
    """
    absolutes = [part for part in residual.atoms(sp.Abs) if part.has(variable)]
    product = sp.S.One
    for part in absolutes:
        polynomial = _polynomial(part.args[0], variable)
        if polynomial is None or polynomial.domain not in (sp.ZZ, sp.QQ):
            return None
        product *= part.args[0]
    try:
        polynomial = sp.Poly(product, variable).sqf_part()
        roots = polynomial.real_roots()
        isolating = [interval for interval, _ in polynomial.intervals()]
    except Exception:
        return None
    if roots:
        samples = [sp.Rational(isolating[0][0]) - 1]
        samples += [
            (sp.Rational(isolating[i][1]) + sp.Rational(isolating[i + 1][0])) / 2
            for i in range(len(roots) - 1)
        ]
        samples.append(sp.Rational(isolating[-1][1]) + 1)
    else:
        samples = [sp.S.Zero]
    ends = [sp.S.NegativeInfinity, *roots, sp.S.Infinity]
    found: list[sp.Set] = []
    for index, sample in enumerate(samples):
        low, high = ends[index], ends[index + 1]
        signs = {}
        for part in absolutes:
            sign = sp.sign(part.args[0].subs(variable, sample))
            if sign == 0:
                return None
            signs[part] = sign * part.args[0]
        piece = sp.expand(residual.xreplace(signs))
        if piece.is_zero:
            found.append(sp.Interval.open(low, high))
            continue
        values = _values(piece, variable)
        if not isinstance(values, sp.FiniteSet):
            return None
        for value in values.args:
            if _imaginary(value):
                continue
            inside = [
                value.is_extended_real,
                low.is_infinite or (value - low).is_positive,
                high.is_infinite or (high - value).is_positive,
            ]
            if False in inside:
                continue
            if None in inside:
                return None
            found.append(sp.FiniteSet(value))
    for root in roots:
        vanishes = _vanishes_at(residual, variable, root)
        if vanishes is None:
            return None
        if vanishes:
            found.append(sp.FiniteSet(root))
    return sp.Union(*found)


# SymPy limitation, still in 1.15.0rc3: solveset inverts `exp(x*log(3)) - 5` but gives up
# (ConditionSet) on `3**x - 5`. Reported as https://github.com/sympy/sympy/issues/11307.
def _exponential(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The solutions of `residual` with powers of positive numbers or of parameters
    rewritten as powers of `#e`, or None if that doesn't help, since `solveset` inverts
    `#e^x = c` but not `3^x = c`. A power of a parameter `b^x` is `#e^(x*LN(b))` on the
    principal branch, which is what makes `a*b^x = c*d^x` solvable.
    """

    def rewritable(part: sp.Basic) -> bool:
        return (
            part.is_Pow
            and part.base is not sp.E
            and not part.base.has(variable)
            and (part.base.is_positive is True or not part.base.is_number)
            and part.exp.has(variable)
        )

    rewritten = residual.replace(
        rewritable, lambda part: sp.exp(part.exp * sp.log(part.base))
    )
    if rewritten == residual:
        return None
    try:
        found = sp.solveset(rewritten, variable, sp.S.Complexes)
    except Exception:
        return None
    found = _candidates_checked(found, rewritten, variable)
    return None if found.has(sp.ConditionSet) else found


# SymPy issue, still in 1.15.0rc3: `roots(x**3 + x + I, x, trig=True)` is the roots of
# `x**3 + x - I`. Viete's form divides by `sqrt(-p/3)`, and sympy multiplies by
# `sqrt(-3/p)` instead, which is minus the reciprocal where `p` is positive. It uses the
# form where the discriminant is positive, which takes a negative `p` if the coefficients
# are real, but not if they are complex. Where `p` is 0 it divides by it: `(x + I)**3 -
# 2*I` has no roots but `nan`. Comparing a discriminant that isn't real with 0 raises
# TypeError, as for `x**3 + x + 1 + I`. And with or without `trig`, a `p` that is 0 only
# once multiplied out is not seen to be: `(x + 1 + I)**3 - 2` has the root `-1 - I`, three
# times.
def _cubic_roots(polynomial: sp.Poly, trig: bool = False) -> list[sp.Basic]:
    """Sympy's `roots_cubic`, right for complex coefficients too.

    The depressed cubic `t^3 + p*t + q` at `t = 2*r*COS(w)`, with `r = SQRT(-p/3)`, is
    `2*r^3*COS(3*w) + q`, and `r^3` is `-p*r/3`. So it is zero where `COS(3*w)` is
    `3*q/(2*p*r)`, for every complex `q` and every `p` but 0. For that `p` the roots are
    the cube roots of `-q`.
    """
    a, b, c, d = polynomial.all_coeffs()
    p = sp.expand(sp.expand(3 * a * c - b**2) / (3 * a**2))
    q = sp.expand((2 * b**3 - 9 * a * b * c + 27 * a**2 * d) / (27 * a**3))
    if p.is_zero:
        root = -sp.cbrt(q) if q.is_positive else sp.cbrt(-q)
        turn = sp.sqrt(3) * sp.I / 2
        turns = (sp.S.One, turn - sp.S.Half, -turn - sp.S.Half)
        return [root * unity - b / 3 / a for unity in turns]
    if trig:
        # Over `a^4`, the discriminant of the cubic.
        discriminant = sp.expand(-4 * p**3 - 27 * q**2)
        if discriminant.is_positive:
            root = sp.sqrt(-p / 3)
            angle = sp.acos(sp.expand(3 * q / (2 * p)) / root) / 3
            return [
                2 * root * sp.cos(angle - 2 * sp.pi * k / 3) - b / 3 / a for k in range(3)
            ]
    return _sympy_roots_cubic(polynomial)


# `roots` solves each cubic factor by it, wherever it is called from.
_sympy_roots_cubic = polyroots.roots_cubic
polyroots.roots_cubic = _cubic_roots


def _binomial_roots(polynomial: sp.Poly) -> dict[sp.Basic, int] | None:
    """The roots of `a*x^n + b` for real `-b/a`, as one real root times each root of
    unity, or None; also of `a*(x + c)^n + b` for rational `c`.

    `roots` distributes the real root into every term, so `x^100 = 12` would repeat the
    hundredth root of 12 three times per solution.
    """
    degree = polynomial.degree()
    terms = polynomial.terms()
    if degree < 2:
        return None
    if len(terms) > 2 and degree > 4:
        # `(x + c)^n = d` multiplied out: shifted by `c`, it is binomial again, and
        # `roots` would take long over its many terms. Up to quartics `roots` has
        # formulas, which write the roots more simply.
        coefficients = polynomial.all_coeffs()
        shift = coefficients[1] / (degree * coefficients[0])
        if not shift.is_Rational:
            return None
        try:
            shifted = polynomial.to_field().shift(-shift)
        except Exception:
            return None
        if len(shifted.terms()) != 2:
            return None
        found = _binomial_roots(shifted)
        if found is None:
            return None
        return {root - shift: count for root, count in found.items()}
    if len(terms) != 2 or terms[1][0] != (0,):
        return None
    value = -terms[1][1] / terms[0][1]
    if not (value.is_number and value.is_extended_real and value.is_nonzero):
        return None
    unit = sp.Dummy("unit")
    sign = 1 if value.is_positive else -1
    unity = sp.roots(sp.Poly(unit**degree - sign, unit), trig=True)
    if sum(unity.values()) != degree:
        return None
    modulus = sp.Abs(value) ** sp.Rational(1, degree)
    return {modulus * root: 1 for root in unity}


def _factored_by_formulas(polynomial: sp.Poly) -> dict[sp.Basic, int] | None:
    """The roots of a polynomial with real coefficients that has a factor written by
    formula, each factor solved separately, or None. The formulas are Cardano's for a
    cubic with one real root (see `_cardano_roots`) and the square roots of conjugate
    pairs for a polynomial in the square of the variable (see `_even_roots`). Since
    `roots` also factors, this loses nothing.
    """
    try:
        if polynomial.degree() < 3 or not _real_coefficients(polynomial):
            return None
        _, factors = polynomial.factor_list()
        written = [
            _cardano_roots(factor) or _even_roots(factor) for factor, _ in factors
        ]
        if not any(written):
            return None
        found: dict[sp.Basic, int] = {}
        for (factor, multiplicity), roots in zip(factors, written):
            for root, count in (roots or sp.roots(factor, trig=True)).items():
                found[root] = found.get(root, 0) + count * multiplicity
        return found
    except Exception:
        return None


def _real_coefficients(polynomial: sp.Poly) -> bool:
    """Whether the coefficients of `polynomial` are rational, or polynomials with
    rational coefficients in real parameters."""
    domain = polynomial.domain
    if domain in (sp.ZZ, sp.QQ):
        return True
    return (
        domain.is_PolynomialRing
        and domain.domain in (sp.ZZ, sp.QQ)
        and all(symbol.is_extended_real is True for symbol in domain.symbols)
    )


@dataclass(frozen=True)
class _Cardano:
    """Cardano's radicals for a cubic with real coefficients and one real root.

    The roots are `shift + U + V` and `shift - (U + V)/2 +- SQRT(3)*#i*(U - V)/2`,
    with `U` and `V` the real cube roots that the formula adds, each `scale` times a
    sign times a real cube root of a positive radicand: `U = scale*first` and `V =
    scale*second`. `depressed` is the `p` of the depressed cubic `t^3 + p*t + q`, and
    `U*V = -p/3`.
    """

    shift: sp.Basic
    scale: sp.Basic
    first: sp.Basic
    second: sp.Basic
    depressed: sp.Basic

    @property
    def real(self) -> sp.Basic:
        return self.shift + self.scale * (self.first + self.second)

    def pair(self) -> _Pair:
        """The two complex roots as a conjugate pair. The square of their modulus is
        `(shift - (U + V)/2)^2 + 3*(U - V)^2/4`, which is `shift^2 - shift*(U + V) +
        U^2 + V^2 - U*V`, and `U*V` is `-p/3`."""
        first, second, shift = self.first, self.second, self.shift
        scaled = shift / self.scale
        square = sp.expand(
            first**2
            + second**2
            + (self.depressed / 3 + shift**2) / self.scale**2
            - scaled * (first + second)
        )
        return _Pair(
            self.scale,
            sp.expand(scaled - (first + second) / 2),
            sp.sqrt(3) * (first - second) / 2,
            _root_of_sum(square),
        )


def _cardano(polynomial: sp.Poly) -> _Cardano | None:
    """Cardano's radicals for an irreducible cubic with a numeric leading coefficient
    and real coefficients, rational or polynomials in real parameters, where it has
    one real root, or None. A parameter's values must all agree: the discriminant
    `D = q^2/4 + p^3/27` of the depressed cubic `t^3 + p*t + q` is proved positive,
    and the sign of each radicand `-q/2 +- SQRT(D)` is proved.

    With parameters, the radicands are written as Derive 6 writes them: for `x^3 + x =
    a`, `D` is `(27*a^2 + 4)/108`, and the radicands are `SQRT(3)/18` times
    `SQRT(27*a^2 + 4) +- 3*SQRT(3)*a`, the first positive for every `a` and the second
    negative, so that the real root is `2^(2/3)*SQRT(3)*(v - u)/6` with `u` and `v` the
    cube roots of `SQRT(27*a^2 + 4) -+ 3*SQRT(3)*a`. Where `p` is positive, as here,
    so is `D`, and `SQRT(D)` outweighs `q/2`.
    """
    if polynomial.degree() != 3 or not _real_coefficients(polynomial):
        return None
    leading = polynomial.LC()
    if not (leading.is_number and leading.is_nonzero):
        return None
    if not polynomial.is_irreducible:
        return None
    _, b, c, d = (sp.sympify(k) / leading for k in polynomial.all_coeffs())
    shift = -b / 3
    p = sp.expand(c - b**2 / 3)
    q = sp.expand(2 * b**3 / 27 - b * c / 3 + d)
    discriminant = sp.expand(q**2 / 4 + p**3 / 27)
    if discriminant.is_number:
        found = cubics.radicals(q, discriminant)
        return None if found is None else _Cardano(shift, *found, p)
    if not (p.is_positive or discriminant.is_positive):
        return None
    # `D` is `content*primitive`, and the radicands are `-q/2 +- SQRT(content)*SQRT(
    # primitive)`, which is `SQRT(content)` times `SQRT(primitive) -+ offset`.
    content, primitive = discriminant.as_content_primitive()
    root = sp.sqrt(content)
    offset = sp.expand(q / (2 * root))
    scale, upper = sp.expand(sp.sqrt(primitive) - offset).as_content_primitive()
    lower = sp.expand((-sp.sqrt(primitive) - offset) / scale)
    roots = []
    for radicand in (upper, lower):
        sign = 1 if radicand.is_positive else -1 if radicand.is_negative else None
        if sign is None:
            return None
        roots.append(sign * sp.Pow(sp.expand(sign * radicand), sp.Rational(1, 3)))
    return _Cardano(shift, (root * scale) ** sp.Rational(1, 3), *roots, p)


def _cardano_roots(polynomial: sp.Poly) -> dict[sp.Basic, int] | None:
    """The roots of an irreducible cubic with one real root, in Cardano's radicals as
    the original writes them, or None (see `_cardano`).

    For the depressed cubic `t^3 + p*t + q`, the real root is `u + v`, the real cube
    roots of `-q/2 +- SQRT(D)` with `D = q^2/4 + p^3/27` positive, and the complex pair
    is `-(u + v)/2 +- SQRT(3)*#i*(u - v)/2`. `roots` would write `v` as `-p/(3*u)`,
    and take a negative radicand's cube root on the complex principal branch.
    """
    found = _cardano(polynomial)
    if found is None:
        return None
    shift, half, first, second = found.shift, found.scale / 2, found.first, found.second
    mean = -first - second
    spread = sp.sqrt(3) * sp.I * (first - second)
    pair = [shift + half * (mean + sign * spread) for sign in (1, -1)]
    return dict.fromkeys((found.real, *pair), 1)


@dataclass(frozen=True)
class _Pair:
    """A conjugate pair of roots `alpha +- #i*beta`, with `alpha` and `beta` real for
    every value of the parameters, and the modulus `SQRT(alpha^2 + beta^2)`, each
    written as a positive number `scale` times the field's value: `alpha = scale*real`
    and so on. The scale is what a radicand has in common, kept outside the roots."""

    scale: sp.Basic
    real: sp.Basic
    imaginary: sp.Basic
    modulus: sp.Basic

    def roots(self) -> list[sp.Basic]:
        spread = sp.I * self.imaginary
        return [self.scale * (self.real + spread), self.scale * (self.real - spread)]

    def square_roots(self) -> list[_Pair]:
        """The square roots of the pair, as two pairs `+-A +- #i*B`.

        For real `alpha` and `beta` and the modulus `r`, `SQRT((r + alpha)/2)` and
        `SQRT((r - alpha)/2)` are real, as `r` is at least `ABS(alpha)`. Then `(A +
        #i*B)^2` is `A^2 - B^2 + 2*#i*A*B`, which is `alpha + #i*ABS(beta)`, so the
        four values `+-A +- #i*B` are the square roots of `alpha + #i*beta` and of
        `alpha - #i*beta`, whatever the sign of `beta`. Their own modulus is
        `SQRT(r)`.
        """
        scale = sp.sqrt(self.scale)
        across = _root_of_sum((self.modulus + self.real) / 2)
        up = _root_of_sum((self.modulus - self.real) / 2)
        modulus = _root_of_sum(self.modulus)
        return [
            _Pair(scale, across, up, modulus),
            _Pair(scale, -across, up, modulus),
        ]


def _root_of_sum(value: sp.Basic) -> sp.Basic:
    """The square root of `value` with its rational content taken out: `SQRT(SQRT(c)/12
    + u/24)` is `SQRT(6)*SQRT(2*SQRT(c) + u)/12`."""
    content, primitive = sp.expand(value).as_content_primitive()
    return sp.sqrt(content) * sp.sqrt(primitive)


def _even_roots(polynomial: sp.Poly) -> dict[sp.Basic, int] | None:
    """The roots of a polynomial in the square of its variable whose inner polynomial
    has a conjugate pair of roots with known real and imaginary parts, as the square
    roots of the inner roots, or None.

    A pair `alpha +- #i*beta` has the four square roots `+-A +- #i*B` (see
    `_Pair.square_roots`), each part a real radical, where the principal square roots
    of the pair would be roots of complex numbers. Any other inner root `y` gives
    `+-SQRT(y)`. `x^6 + x^2 = a` is a cubic in `x^2` with one real root `y` and a
    pair, which Derive 6 writes in this way, but for a `SIGN` of the imaginary part
    of the pair, which the four together don't need.
    """
    split = _split_even(polynomial)
    if split is None:
        return None
    singles, pairs = split
    found: dict[sp.Basic, int] = {}
    for scale, value, count in singles:
        found[scale * value] = found.get(scale * value, 0) + count
    for pair, count in pairs:
        for value in pair.roots():
            found[value] = found.get(value, 0) + count
    return found


#: Roots of a polynomial taken apart: single roots, each a positive number times a
#: value, and conjugate pairs, each with its multiplicity.
_Split = tuple[list[tuple[sp.Basic, sp.Basic, int]], list[tuple["_Pair", int]]]


def _split_even(polynomial: sp.Poly) -> _Split | None:
    """The roots of a polynomial in the square of its variable, as single roots and
    conjugate pairs with their multiplicities, or None unless there is a pair. A
    single root `y` of the inner polynomial gives `+-SQRT(y)`."""
    if polynomial.degree() < 4 or any(k % 2 for (k,), _ in polynomial.terms()):
        return None
    inner = sp.Poly.from_dict(
        {(k // 2,): c for (k,), c in polynomial.terms()},
        polynomial.gen,
        domain=polynomial.domain,
    )
    split = _roots_split(inner)
    if split is None:
        return None
    singles, pairs = split
    rooted = [
        (sp.sqrt(scale), sign * _root_of_sum(value), count)
        for scale, value, count in singles
        for sign in (1, -1)
    ]
    halves = [(half, count) for pair, count in pairs for half in pair.square_roots()]
    return rooted, halves


def _roots_split(polynomial: sp.Poly) -> _Split | None:
    """The roots of a polynomial with real coefficients, as single roots and conjugate
    pairs with known real and imaginary parts, factor by factor, or None unless there
    is a pair. A cubic factor gets them from `_cardano`, a quadratic one where its
    discriminant is proved negative, and a polynomial in the square of the variable
    from its own inner polynomial. Other factors of degree at most 3 give single roots
    from `roots`, a rational cubic having three real ones where `_cardano` doesn't
    write it; a cubic with parameters that `_cardano` doesn't write, or a factor of
    higher degree, gives None.
    """
    singles: list[tuple[sp.Basic, sp.Basic, int]] = []
    pairs: list[tuple[_Pair, int]] = []
    _, factors = polynomial.factor_list()
    for factor, multiplicity in factors:
        degree = factor.degree()
        found = _cardano(factor) if degree == 3 else None
        if found is not None:
            scaled = sp.expand(found.shift / found.scale + found.first + found.second)
            singles.append((found.scale, scaled, multiplicity))
            pairs.append((found.pair(), multiplicity))
            continue
        quadratic = _quadratic_pair(factor) if degree == 2 else None
        if quadratic is not None:
            pairs.append((quadratic, multiplicity))
            continue
        even = _split_even(factor)
        if even is not None:
            singles.extend(
                (scale, value, count * multiplicity) for scale, value, count in even[0]
            )
            pairs.extend((pair, count * multiplicity) for pair, count in even[1])
            continue
        if degree > 3 or (degree == 3 and factor.domain not in (sp.ZZ, sp.QQ)):
            return None
        roots = sp.roots(factor, trig=True)
        if sum(roots.values()) != degree:
            return None
        singles.extend(
            (sp.S.One, root, count * multiplicity) for root, count in roots.items()
        )
    if not pairs:
        return None
    return singles, pairs


def _quadratic_pair(polynomial: sp.Poly) -> _Pair | None:
    """The roots of `a*y^2 + b*y + c` as a conjugate pair where the discriminant is
    proved negative, or None. The real part is `-b/(2*a)` and the modulus `SQRT(c/a)`,
    the roots being conjugates whose product is `c/a`."""
    a, b, c = polynomial.all_coeffs()
    if not a.is_number:
        return None
    discriminant = sp.expand(b**2 - 4 * a * c)
    if discriminant.is_negative is not True:
        return None
    return _Pair(
        sp.S.One,
        sp.expand(-b / (2 * a)),
        _root_of_sum(-discriminant / (4 * a**2)),
        _root_of_sum(c / a),
    )


# SymPy limitation, still in 1.15.0rc3: solveset gives up (ConditionSet) on Lambert W
# equations such as `x - log(x) - 2`, which solve answers on the branches 0 and -1.
# Covered by the feature request https://github.com/sympy/sympy/issues/12243.
def _inverted(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """What `solve` finds where `solveset` gives up, or None.

    `solve` can invert Lambert W where `_lambert` doesn't (`x = LN(x) + 2`), and answers
    on both real branches. It respects the variable's real assumption, so an empty
    answer means only "no real solution" and isn't accepted; nor are inexpressible
    solutions or ones that don't check out.
    """
    try:
        found = sp.solve(residual, variable)
    except Exception:
        return None
    if not found or not all(
        is_written(value) and _satisfies(residual, variable, value) for value in found
    ):
        return None
    return sp.FiniteSet(*found)


# SymPy behavior, as documented: solveset answers `z*(x - r)**k - 1` with a symbolic `k`
# by a ConditionSet, having no method for it. Solve's `r + (1/z)**(1/k)` solves it only
# generically for principal powers, and is the answer as Branch Any takes them.
def _inverted_whatever(residual: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """What `solve` finds, as `_inverted`, checked as Branch Any takes powers, where a
    power of a power is one power whatever the base: `z*(x - r)^k = 1` is solved by `x =
    r + (1/z)^(1/k)`, which ODE.MTH's `POLES` needs for the hypergeometric equation.

    A product is solved factor by factor, and a power to an exponent not known to be
    positive is no factor that vanishes: `(1 - z*(x - r)^k)*(x - r)^(1 - k)` is zero
    only where its first factor is."""
    if residual.is_Mul:
        found = []
        for factor in residual.args:
            if not factor.has(variable):
                continue
            base, exponent = factor.as_base_exp()
            if not exponent.is_Number and exponent.is_positive is not True:
                continue
            values = _inverted_whatever(factor, variable)
            if values is None:
                return None
            found.extend(values)
        return sp.FiniteSet(*found) if found else None
    try:
        found = sp.solve(residual, variable)
    except Exception:
        return None

    def checks(value: sp.Basic) -> bool:
        try:
            left = sp.powdenest(residual.subs(variable, value), force=True)
            return sp.simplify(left).is_zero is True
        except Exception:
            return False

    if not found or not all(is_written(value) and checks(value) for value in found):
        return None
    return sp.FiniteSet(*found)


@functools.lru_cache(maxsize=32)
def _simplified_zero(left: sp.Basic) -> bool | None:
    """Share the simplification in `_satisfies` and `_fails` when their two ways
    of substituting the candidate yield the same residual."""
    return sp.simplify(left).is_zero


forgotten(_simplified_zero.cache_clear)


# SymPy limitation, still in 1.15.0rc3: simplify can't prove that a Lambert W value solves
# its equation: `x - log(x) - 2` at `-LambertW(-exp(-2), -1)` stays undecided, as does
# `x*exp(x) - 1` at `LambertW(1)`, which is https://github.com/sympy/sympy/issues/29737,
# with open PR 29738.
def _satisfies(residual: sp.Basic, variable: sp.Symbol, value: sp.Basic) -> bool:
    """Whether substituting `value` is proved to make `residual` vanish, applying Lambert
    W identities that simplification misses.
    """
    try:
        left = residual.subs(variable, value)
        if _simplified_zero(left) is True:
            return True
        if left.has(sp.exp) and _exponentials_cancel(left):
            return True
        if left.free_symbols or not left.has(sp.LambertW):
            return False
        return sp.simplify(_unwound(left)).is_zero is True
    except Exception:
        return False


def _exponentials_cancel(left: sp.Basic) -> bool:
    """Whether a sum of exponentials is proved zero by dividing it by its first term and
    combining each quotient of exponentials into one, with its exponent cancelled: at
    `x = (LN(c) - LN(a))/(LN(b) - LN(d))`, `a*#e^(x*LN(b)) - c*#e^(x*LN(d))` is `a`
    times `1 - c/a*#e^(LN(c) - LN(a))`.
    """
    terms = sp.Add.make_args(sp.expand(left))
    if len(terms) < 2:
        return False
    ratio = sp.powsimp(sp.expand(left / terms[0]), combine="exp")
    ratio = ratio.replace(
        lambda e: isinstance(e, sp.exp),
        lambda e: sp.exp(sp.cancel(sp.together(e.args[0]))),
    )
    return sp.simplify(ratio).is_zero is True


def _unwound(expression: sp.Basic) -> sp.Basic:
    """The expression with Lambert W identities applied, for `W` a branch of
    `LAMBERTW(z)`.

    `#e^(k*W)` becomes `(z/W)^k`, and `LN(c*W)` becomes `LN(c*z) - W` where `c*W` is
    real and positive or `c` is 1 and `W` real, since `W*#e^W` is `z` on every branch.
    Two rounds, since rewriting a logarithm can expose an exponential of it.
    """

    def exponential(call: sp.exp) -> sp.Basic | None:
        multiple, branch = sp.expand(call.args[0]).as_coeff_Mul()
        if not (isinstance(branch, sp.LambertW) and multiple.is_Integer):
            return None
        return (branch.args[0] / branch) ** multiple

    def logarithm(call: sp.log) -> sp.Basic | None:
        argument = call.args[0]
        for sign in (1, -1):
            branch = sign * argument
            if not isinstance(branch, sp.LambertW):
                continue
            real = branch.is_extended_real is True
            if (sign == 1 and real) or (real and (sign * branch).is_positive is True):
                return sp.log(sign * branch.args[0]) - branch
        return None

    expression = expression.rewrite(sp.exp)
    for _ in range(2):
        expression = expression.replace(
            lambda e: isinstance(e, sp.exp) and exponential(e) is not None, exponential
        )
        expression = expression.replace(
            lambda e: isinstance(e, sp.log) and logarithm(e) is not None, logarithm
        )
        expression = sp.expand_log(sp.powsimp(sp.expand_power_exp(expression)))
    return expression


# SymPy issue, still in 1.15.0rc3: solveset returns values that don't satisfy the
# equation: -2 for `log(x) + log(x - 1) - log(6)`, `tan(2)` for `atan(x) - 2`, `sin(2)`
# for `asin(x) - 2`. The logarithms are item W8 of
# https://github.com/sympy/sympy/issues/31017 and
# https://github.com/sympy/sympy/issues/31254, with open PR 31298; the inverse
# trigonometric functions are https://github.com/sympy/sympy/issues/30114, with open PR
# 30146.
def _fails(residual: sp.Basic, variable: sp.Symbol, value: sp.Basic) -> bool:
    """Whether substituting `value` into `residual` provably leaves it nonzero.

    Combining logarithms turns `LN(x) + LN(x - 1) = LN(6)` into `x*(x - 1) = 6`,
    offering the false solution -2. Only decided results drop a candidate.
    """
    try:
        left = residual.xreplace({variable: value})
        if left.free_symbols:
            return False
        return _simplified_zero(left) is False
    except Exception:
        return False


# SymPy issue, still in 1.15.0rc3: solveset over the complexes answers `sqrt(x) - a` with
# `{a**2}` unconditionally, though for real `a < 0` it is no solution. Related to item
# V261 of https://github.com/sympy/sympy/issues/31275, about a test that asserts the
# unconditional answer to a similar equation.
def _guarded(
    residual: sp.Basic,
    variable: sp.Symbol,
    value: sp.Basic,
    signs: bool = True,
    principal: bool = True,
    real: bool = False,
) -> sp.Basic | None:
    """A candidate of an equation with a root of the variable, under the condition on
    its parameter for which it is a solution, or None if it is a solution for none.

    Squaring away a root can bring in a value that solves the equation only for some
    values of a parameter: `SQRT(x) = a` gives `a^2`, which is a solution where `a >=
    0`, so the answer is `IF(a >= 0, a^2)`. The condition is found by splitting on the
    signs the roots of the substituted equation depend on (`_sign_guard`, unless
    `signs` is off because the caller tried it), or by solving the substituted equation
    for a single real parameter, exactly; anything else leaves the candidate as it is.
    The principal guard applies to ordinary Pow, including powers
    generated on the Real branch. Signed odd roots carry a distinct
    head. Branch Any permits all phases.
    """
    arc = _arc_guard(residual, variable, value, real)
    if arc is not None:
        return None if arc is sp.S.EmptySet else arc
    radical = any(
        power.has(variable) and not power.exp.is_integer
        for power in residual.atoms(sp.Pow)
    )
    parameters = value.free_symbols
    if radical and parameters:
        isolated = _isolated_root_guard(residual, variable, value, principal)
        if isolated is not None:
            return None if isolated is sp.S.EmptySet else isolated
    if radical and signs:
        signed = _sign_guard(residual, variable, value)
        if signed is not None:
            return None if signed is sp.S.EmptySet else signed
    if not radical or len(parameters) != 1:
        return value
    (parameter,) = parameters
    if parameter.is_real is not True:
        return value
    try:
        check = sp.simplify(residual.xreplace({variable: value}))
        if check.is_zero:
            return value
        if _odd_root_inside(check, parameter):
            # Sympy can't be trusted with it (see `_odd_root_inside`).
            holds = _relation_by_pieces(sp.Eq(check, 0), parameter)
        else:
            holds = sp.solveset(check, parameter, sp.S.Reals)
        if holds is None or holds.has(sp.ConditionSet):
            return value
        if holds is sp.S.EmptySet:
            return None
        if holds == sp.S.Reals:
            return value
        condition = holds.as_relational(parameter)
    except Exception:
        return value
    return sp.Piecewise((value, condition))


#: The inverse trigonometric functions whose inversion `_arc_guard` guards: the forward
#: function, the range of real values as the bounds of a relation `low < w < high`
#: (`<=` where the flag says the end is included), and the sign of the imaginary part
#: of the non-real values whose real part is `high`, those at `low` having the other.
#: Every non-real value whose real part is strictly between the bounds is in the range,
#: and none outside them; at an end, the branch cut takes one side: `ATAN(2*#i)` is
#: `pi/2 + #i*LN(3)/2`, `ASIN(2)` is `pi/2 - #i*LN(SQRT(3) + 2)`, and `ACOS(2)` is
#: `#i*LN(SQRT(3) + 2)`, at its lower end.
_ARC_RANGES = {
    sp.atan: (sp.tan, -sp.pi / 2, sp.pi / 2, False, 1),
    sp.asin: (sp.sin, -sp.pi / 2, sp.pi / 2, True, -1),
    sp.acos: (sp.cos, sp.S.Zero, sp.pi, True, -1),
}


# SymPy issue, still in 1.15.0rc3: solveset answers `atan(x) - a`, `2*atan(x) - a` and
# `acos(x) - 2*a - 1` with `tan(a)`, `tan(a/2)` and `cos(2*a + 1)` unconditionally, though
# each is a solution only where the angle is in the inverse's range (the parametric form
# of https://github.com/sympy/sympy/issues/30114).
def _arc_guard(
    residual: sp.Basic, variable: sp.Symbol, value: sp.Basic, real: bool = False
) -> sp.Basic | None:
    """A candidate of an equation with one inverse trigonometric function of the
    variable, under the condition that the inverse takes the angle back, the empty set
    if it does for no value, or None if the equation is not of that form.

    Inverting `2*ATAN(c) = x0` gives `c = TAN(x0/2)`, but `ATAN(TAN(x0/2))` is `x0/2`
    only where `-pi/2 < x0/2 < pi/2`, so the answer is `IF(-pi < x0 < pi, TAN(x0/2))`.
    The candidate must solve the equation once the inverse is replaced by that angle,
    which is proved by substitution; the condition is stated for real parameters only.
    The angle is the forward function's argument in the candidate, or, where the
    equation is a polynomial in the inverse, one of the values it gives the inverse, so
    that `ACOS(c) = -a` gives `IF(-pi <= a <= 0, COS(a))`, `COS(-a)` being `COS(a)`, and
    `ATAN(c)^2 = a` gives `IF(a < pi^2/4, -TAN(SQRT(a)))` for the root `-SQRT(a)`. Where
    the candidate is the forward function at several of them, it is a solution where
    one of them is in the range (see `_arc_condition`). With `real` the candidate must
    be real as well.
    """
    arcs = [arc for arc in residual.atoms(*_ARC_RANGES) if arc.has(variable)]
    if len(arcs) != 1 or not value.free_symbols:
        return None
    if any(symbol.is_real is not True for symbol in value.free_symbols):
        return None
    (arc,) = arcs
    forward, *strip = _ARC_RANGES[arc.func]
    try:
        # A family's representative may come with its logarithms in parts.
        value = polar_logarithms(value)
        inner = sp.simplify(arc.args[0].xreplace({variable: value}))
        unknown = sp.Dummy("arc")
        rest = residual.xreplace({arc: unknown})
        angles = []
        if isinstance(inner, forward):
            angles.append(inner.args[0])
        polynomial = None if rest.has(variable) else _polynomial(rest, unknown)
        if polynomial is not None and 1 <= polynomial.degree() <= _ARC_DEGREE:
            # The values the equation gives the inverse, which the forward function at
            # them may have lost: TAN(-a) is -TAN(a), and COS(-a) is COS(a).
            angles.extend(sp.roots(polynomial))
        matching = []
        for angle in angles:
            if (
                angle not in matching
                and not angle.has(variable)
                and sp.simplify(forward(angle) - inner) == 0
                and sp.simplify(rest.xreplace({variable: value, unknown: angle})) == 0
            ):
                matching.append(angle)
        conditions = [_arc_condition(angle, *strip, real) for angle in matching]
        if not conditions or any(condition is None for condition in conditions):
            return None
        parameters = set().union(*(angle.free_symbols for angle in matching))
        if len(parameters) == 1 and all(isinstance(c, sp.Set) for c in conditions):
            (parameter,) = parameters
            holds = sp.Union(*conditions)
            if holds == sp.S.Reals:
                return value
            if holds is sp.S.EmptySet:
                return sp.S.EmptySet
            condition = holds.as_relational(parameter)
        else:
            condition = sp.Or(
                *(
                    each.as_relational(next(iter(angle.free_symbols)))
                    if isinstance(each, sp.Set)
                    else each
                    for angle, each in zip(matching, conditions)
                )
            )
            if condition is sp.true:
                return value
            if condition is sp.false:
                return sp.S.EmptySet
    except Exception:
        return None
    return sp.Piecewise((value, condition))


#: The highest degree of a polynomial in an inverse trigonometric function whose roots
#: `_arc_guard` takes for the angles of its candidates.
_ARC_DEGREE = 4


def _arc_condition(
    angle: sp.Basic,
    low: sp.Basic,
    high: sp.Basic,
    closed: bool,
    upper: int,
    real: bool,
) -> sp.Set | sp.Basic | None:
    """Where `angle` is in the range of an inverse trigonometric function, given as in
    `_ARC_RANGES`: the set of values of its one real parameter, or a condition stated as
    it is, or None if that isn't decided exactly.

    A real angle is compared with the bounds. One that may not be real, as `SQRT(a)`,
    is taken apart into its real and imaginary parts (see `_arc_strip`, which `real`
    restricts to the angles that give a real candidate); where that fails, as for
    `LN(a)`, the condition is the real angles in the range, which leaves out the values
    of the parameter where the angle is non-real and in the range nonetheless, and
    where sympy can't be trusted to solve it (see `_odd_root_inside`) it is undecided.
    A condition in several parameters is stated as it is; so is one that sympy would
    solve over one period only (see `_repeating`)."""
    below = sp.Le if closed else sp.Lt
    parameters = angle.free_symbols
    if len(parameters) == 1:
        (parameter,) = parameters
        if angle.is_extended_real is not True:
            strip = _arc_strip(angle, parameter, low, high, closed, upper, real)
            if strip is not None:
                return strip
    condition = sp.And(below(low, angle), below(angle, high))
    if condition is sp.true:
        return sp.S.Reals
    if condition is sp.false:
        return sp.S.EmptySet
    if len(parameters) != 1:
        return condition
    if any(_repeating(each, parameter) for each in condition.atoms(Relational)):
        # Solved over one period only (see `_repeating`): stated as it is.
        return _decided_relations(condition, parameter, sp.S.Reals)
    if _odd_root_inside(angle, parameter):
        return None
    holds = sp.Intersection(
        *(
            sp.solveset(relation, parameter, sp.S.Reals)
            for relation in sp.And.make_args(condition)
        )
    )
    return None if holds.has(sp.ConditionSet) else holds


# SymPy bug, still in 1.15.0rc3: solveset solves an equation or an inequality over the
# reals with an odd root of a base that may be negative wrongly, as `a**(1/3) + 1` having
# the zero -1, `a**(1/3) > -1` being `EmptySet` and `a**(1/3) < 2` being
# `Interval.open(-oo, 8)`, though `a**(1/3)`, the principal root, isn't real for a
# negative `a`. It finds the domain and the zeros as if the root were the real one
# (`continuous_domain` is all reals), while testing a point between them takes the
# principal one. A square root or another even one is solved right, and so is an odd
# root of a base that is nonnegative for every real value of the parameter. Restricting
# the domain doesn't help: `a**(1/3) > -1` over the positive values is `EmptySet` still,
# as is `Gt(t**(1/3) + 2, 0, evaluate=False)` for a positive symbol `t`, from the zero -8
# of the real root. Splitting the line where the base changes sign, with the base written
# as a power that takes its roots (see `_radicand_pieces`), leaves sympy no root to solve.
def _odd_root_inside(expression: sp.Basic, parameter: sp.Symbol) -> bool:
    """Whether `expression` has a power of a base in `parameter` that may be negative
    with an exponent that is neither an integer nor a fraction with an even
    denominator, where sympy's solving over the reals can't be trusted."""
    return any(
        power.base.has(parameter)
        and power.exp.is_integer is not True
        and not (power.exp.is_Rational and power.exp.q % 2 == 0)
        and power.base.is_nonnegative is not True
        for power in expression.atoms(sp.Pow)
    )


def _radicand_pieces(
    expression: sp.Basic, parameter: sp.Symbol
) -> list[tuple[sp.Basic, sp.Symbol, sp.Set]] | None:
    """The real line split where the one radicand in `expression`, linear in its only
    symbol `parameter`, changes sign, or None if it has roots of several bases, or of
    one that isn't linear. Each piece is the value of `parameter` on it, written in a
    symbol local to the piece, that symbol, and the values the symbol takes. A radicand
    `a` with roots whose orders have the least common multiple `n` is `s^n` and `-s^n`
    for a positive `s`, and 0, so that on each piece a root of it is a multiple of a
    power of `s`, whose real and imaginary parts sympy writes out (see `_parts_at`):
    `a^(1/3)` is `s` and `(1/2 + #i*SQRT(3)/2)*s`. Without a root the whole line is one
    piece."""
    if expression.free_symbols - {parameter}:
        return None
    bases = {
        power.base
        for power in expression.atoms(sp.Pow)
        if not power.exp.is_integer and power.base.has(parameter)
    }
    if not bases:
        return [(parameter, parameter, sp.S.Reals)]
    if len(bases) > 1:
        return None
    (base,) = bases
    line = _polynomial(base, parameter)
    if line is None or line.degree() != 1:
        return None
    slope, offset = line.all_coeffs()
    order = math.lcm(
        *(
            int(power.exp.q)
            for power in expression.atoms(sp.Pow)
            if power.base == base and power.exp.is_Rational
        )
    )
    size = sp.Dummy("size", positive=True)
    positive = sp.Interval.open(0, sp.oo)
    return [
        ((size**order - offset) / slope, size, positive),
        ((-(size**order) - offset) / slope, size, positive),
        # The point where the radicand is 0, as a set of one element.
        (-offset / slope, sp.Dummy("point"), sp.FiniteSet(0)),
    ]


def _parts_at(
    expression: sp.Basic, parameter: sp.Symbol, at: sp.Basic
) -> tuple[sp.Basic, sp.Basic] | None:
    """The real and imaginary parts of `expression` where `parameter` is `at`, written
    out, or None if sympy leaves them to RE, IM or an argument."""
    placed = sp.expand_complex(expression.xreplace({parameter: at}))
    across, up = placed.as_real_imag()
    if any(part.has(sp.re, sp.im, sp.arg, sp.atan2) for part in (across, up)):
        return None
    return across, up


def _solved_within(
    relation: sp.Basic, local: sp.Symbol, within: sp.Set
) -> sp.Set | None:
    """The values of `local` in `within` at which `relation` holds, or None if sympy
    doesn't solve it, or would solve it over one period only (see `_repeating`)."""
    if isinstance(relation, Relational) and _repeating(relation, local):
        return None
    found = sp.solveset(relation, local, within)
    return None if found.has(sp.ConditionSet) else found


#: What `_over_pieces` asks of a piece: given the real and imaginary parts of each
#: expression on it, the piece's local symbol and the values the symbol takes, the
#: values it picks among them, or None if that isn't decided.
_PieceDecision = Callable[
    [list[tuple[sp.Basic, sp.Basic]], sp.Symbol, sp.Set], sp.Set | None
]


def _over_pieces(
    expressions: Sequence[sp.Basic], parameter: sp.Symbol, decide: _PieceDecision
) -> sp.Set | None:
    """The real values of `parameter` that `decide` picks on the pieces of the line
    split where the radicand in `expressions` changes sign (see `_radicand_pieces`), or
    None if a piece isn't decided. A piece where one of `expressions` is undefined, as
    `1/a^(1/3)` is at `a = 0`, has none picked."""
    together = sp.Tuple(*expressions)
    pieces = _radicand_pieces(together, parameter)
    if pieces is None:
        return None
    found = []
    try:
        for at, local, domain in pieces:
            if _undefined_at(together, {parameter: at}):
                continue
            parts = [_parts_at(expression, parameter, at) for expression in expressions]
            if any(part is None for part in parts):
                return None
            picked = decide(parts, local, domain)
            if picked is None:
                return None
            image = _monotonic_image(picked, local, at)
            if image is None:
                return None
            found.append(image)
        holds = sp.Union(*found)
        if holds.has(sp.ImageSet) or holds.is_subset(sp.S.Reals) is not True:
            return None
    except Exception:
        return None
    return holds


# SymPy bug, fixed in 1.15.0rc3: imageset closes an open end of an interval mapped by a
# function that isn't linear, as `Lambda(u, u**3)`, `u` positive, mapping
# `Interval.open(0, 1)` to `Interval.Ropen(0, 1)`.
def _monotonic_image(found: sp.Set, local: sp.Symbol, at: sp.Basic) -> sp.Set | None:
    """The image of `found`, a set of values of `local`, under `at`, which is monotonic
    in `local` over them, or None if `found` isn't points and intervals."""
    if at == local:
        return found

    def image(point: sp.Basic) -> sp.Basic:
        return at.xreplace({local: point})

    if isinstance(found, sp.Union):
        images = [_monotonic_image(each, local, at) for each in found.args]
        return None if any(each is None for each in images) else sp.Union(*images)
    if isinstance(found, sp.FiniteSet) or found is sp.S.EmptySet:
        return sp.FiniteSet(*(image(point) for point in found))
    if not isinstance(found, sp.Interval):
        return None
    start, end = image(found.start), image(found.end)
    if (end - start).is_extended_nonnegative is True:
        return sp.Interval(start, end, found.left_open, found.right_open)
    if (end - start).is_extended_negative is True:
        return sp.Interval(end, start, found.right_open, found.left_open)
    return None


def _relation_by_pieces(relation: sp.Basic, parameter: sp.Symbol) -> sp.Set | None:
    """The real values of `parameter` at which `relation`, in it alone, holds, solved on
    each side of where its radicand changes sign (see `_over_pieces`), or None. Two
    sides are equal where their real and imaginary parts are, and ordered where both
    are real and their real parts are: `a^(1/3) + 1 >= 0` holds where `a >= 0`, the
    principal `a^(1/3)` not being real for a negative `a`, and `a^(1/3) + 1 = 0` holds
    nowhere."""
    if isinstance(relation, (sp.Equality, sp.Unequality)):

        def equal(
            parts: list[tuple[sp.Basic, sp.Basic]], local: sp.Symbol, domain: sp.Set
        ) -> sp.Set | None:
            ((across, up),) = parts
            found = _solved_within(sp.Eq(up, 0), local, domain)
            if found is None:
                return None
            found = _solved_within(sp.Eq(across, 0), local, found)
            if found is None or isinstance(relation, sp.Equality):
                return found
            return sp.Complement(domain, found)

        return _over_pieces([relation.lhs - relation.rhs], parameter, equal)
    if not isinstance(relation, _ORDERINGS):
        return None

    def ordered(
        parts: list[tuple[sp.Basic, sp.Basic]], local: sp.Symbol, domain: sp.Set
    ) -> sp.Set | None:
        (left, left_up), (right, right_up) = parts
        found = domain
        for up in (left_up, right_up):
            found = _solved_within(sp.Eq(up, 0), local, found)
            if found is None:
                return None
        return _solved_within(relation.func(left, right), local, found)

    return _over_pieces([relation.lhs, relation.rhs], parameter, ordered)


def _arc_strip(
    angle: sp.Basic,
    parameter: sp.Symbol,
    low: sp.Basic,
    high: sp.Basic,
    closed: bool,
    upper: int,
    real: bool,
) -> sp.Set | None:
    """The real values of `parameter` at which `angle`, which may not be real, is in the
    range of an inverse trigonometric function given as in `_ARC_RANGES`, or None if
    they aren't found exactly.

    The real line is split where the one radicand in the angle, linear in the
    parameter, changes sign, so that each piece has the angle's real and imaginary parts
    written out (see `_over_pieces`): `SQRT(a)` is `s` for `a = s^2` and `#i*s` for `a =
    -s^2`, `s` positive. Where the imaginary part is 0 the real part is compared with the
    bounds; elsewhere it must be strictly between them, or at the end the branch cut
    takes for the sign of the imaginary part. So `ATAN(c) = SQRT(a)`
    has `TAN(SQRT(a))` for every `a < pi^2/4`, the negative ones included,
    `ATAN(#i*SQRT(-a))` being `#i*SQRT(-a)`.

    With `real`, only the angles at which the forward function is real count: the real
    ones, and for SIN and COS the non-real ones on an end of the range, where `SIN(pi/2
    - #i*v)` is `COSH(v)`; TAN is real at no non-real angle in the range of ATAN.
    """
    below = sp.Le if closed else sp.Lt

    def within_range(
        parts: list[tuple[sp.Basic, sp.Basic]], local: sp.Symbol, domain: sp.Set
    ) -> sp.Set | None:
        ((across, up),) = parts
        where_real = _solved_within(sp.Eq(up, 0), local, domain)
        if where_real is None:
            return None
        elsewhere = sp.Complement(domain, where_real)
        found = [
            _solved_within(below(low, across), local, where_real),
            _solved_within(below(across, high), local, where_real),
            _solved_within(sp.Lt(low, across), local, elsewhere),
            _solved_within(sp.Lt(across, high), local, elsewhere),
        ]
        if any(each is None for each in found):
            return None
        within = [sp.Intersection(*found[:2])]
        if not real:
            within.append(sp.Intersection(*found[2:]))
        for end, sign in ((high, upper), (low, -upper)):
            if real and not closed:
                break
            ends = _solved_within(sp.Eq(across, end), local, elsewhere)
            if ends is None:
                return None
            if not isinstance(ends, sp.FiniteSet):
                taken = _solved_within(sp.Gt(sign * up, 0), local, ends)
                if taken is None:
                    return None
                within.append(taken)
                continue
            for each in ends:
                side = sign * up.xreplace({local: each})
                if side.is_positive is True:
                    within.append(sp.FiniteSet(each))
                elif side.is_negative is not True:
                    return None
        return sp.Union(*within)

    return _over_pieces([angle], parameter, within_range)


# SymPy limitation, still in 1.15.0rc3: solveset leaves `sqrt(a**2*k**2 + b**2) + k*x -
# y`, solved for k, as an undecided ConditionSet over the two roots of its square.
def _isolated_root_guard(
    residual: sp.Basic, variable: sp.Symbol, value: sp.Basic, principal: bool = True
) -> sp.Basic | None:
    """A candidate of `c*P^(1/n) + R = 0`, one root of the variable alone in it, or of
    `c*SQRT(P) + d*SQRT(S) + R = 0`, two square roots, under the condition that makes
    it a solution: the candidate itself if it is one for all values of the parameters,
    the empty set if for none, or None if the equation is not of that form, the
    candidate doesn't solve its power, or the condition can't be written.

    Each root equals a side free of roots (`_root_sides`), `P^(1/n) = Q`. The candidate
    solves `P = Q^n`, proved by substitution, so `P^(1/n)` is one of the nth roots of
    `Q^n` there, and it is `Q` exactly where `Q` is in the range of the principal root
    (`_principal_condition`): `SQRT(a^2*k^2 + b^2) + k*x = y` gives each root of the
    square where `y - k*x >= 0`, `x^(1/3) = a` gives `a^3` where `a >= 0`, and `SQRT(x)
    = 1 + #i*y` gives `(1 + #i*y)^2` for every `y`, the real part of `1 + #i*y` being
    positive. With two roots both sides must be in the range: `SQRT(x + a) + SQRT(x) =
    3` gives `(a - 9)^2/36`, where the roots are `(9 + a)/6` and `(9 - a)/6`, so it is
    a solution where `-9 <= a <= 9`. Any parameter declared other than real leaves it
    to the caller, and so does a root higher than the square root unless `principal`
    says the branch takes the principal one.
    """
    symbols = value.free_symbols | (residual.free_symbols - {variable})
    if any(symbol.is_real is not True for symbol in symbols):
        return None
    sides = _root_sides(residual, variable)
    if sides is None:
        return None
    if not principal and any(order > 2 for _, _, order in sides):
        return None
    conditions = []
    try:
        for base, other, order in sides:
            raised = sp.simplify((base - other**order).xreplace({variable: value}))
            if raised != 0:
                return None
            side = sp.factor(sp.together(other.xreplace({variable: value})))
            if side.has(sp.nan, sp.zoo, sp.oo):
                return None
            condition = _principal_condition(side, value, order)
            if condition is None:
                return None
            conditions.append(condition)
        condition = sp.And(*conditions)
        if len(conditions) > 1 and len(condition.free_symbols) == 1:
            # Relations in one parameter, each solved for it, are solved together.
            (parameter,) = condition.free_symbols
            holds = _holding(condition, parameter)
            if holds is not None:
                condition = (
                    sp.false
                    if holds is sp.S.EmptySet
                    else holds.as_relational(parameter)
                )
    except Exception:
        return None
    if condition is sp.true:
        return value
    if condition is sp.false:
        return sp.S.EmptySet
    return sp.Piecewise((value, condition))


def _root_sides(
    residual: sp.Basic, variable: sp.Symbol
) -> list[tuple[sp.Basic, sp.Basic, int]] | None:
    """The roots of the variable in `residual = 0`, each as `(P, Q, n)` for `P^(1/n) =
    Q` with `Q` free of roots, such that the equation holds exactly where every one of
    them does; or None if `residual` is not a sum in which one root, or two square
    roots, of the variable stand alone with coefficients free of it.

    One root is isolated: `c*P^(1/n) + R = 0` is `P^(1/n) = -R/c`. With two square
    roots, `c*SQRT(P) + d*SQRT(S) + R = 0`, moving one across and squaring leaves the
    other alone, linearly: `SQRT(P) = (d^2*S - c^2*P - R^2)/(2*R*c)`, and likewise
    `SQRT(S)`. The two sides `Q` and `T` satisfy `c*Q + d*T + R = 0` identically, so
    the equation holds wherever the roots are `Q` and `T`. Where `R` is zero the sides
    are undefined and say nothing; an equation with no `R` at all is not of this form.
    """

    def rooted_in(term: sp.Basic) -> list[sp.Pow]:
        return [
            power
            for power in sp.Mul.make_args(term)
            if isinstance(power, sp.Pow)
            and power.exp.is_Rational
            and power.exp.p == 1
            and power.exp.q > 1
            and power.base.has(variable)
        ]

    terms = sp.Add.make_args(sp.expand(residual))
    roots = sorted(
        {power for term in terms for power in rooted_in(term)},
        key=sp.default_sort_key,
    )
    rest = sp.Add(*(term for term in terms if not rooted_in(term)))
    coefficients = [
        sp.Add(*(term for term in terms if root in rooted_in(term))) / root
        for root in roots
    ]
    if rest.has(*roots) or any(
        coefficient.has(variable) or coefficient.is_zero is not False
        for coefficient in coefficients
    ):
        return None
    if len(roots) == 1:
        (root,), (coefficient,) = roots, coefficients
        return [(root.base, -rest / coefficient, int(root.exp.q))]
    if len(roots) != 2 or rest == 0:
        return None
    first, second = roots
    if first.exp != sp.S.Half or second.exp != sp.S.Half:
        return None
    if first.base.has(second) or second.base.has(first):
        return None
    scale, other_scale = coefficients
    difference = scale**2 * first.base - other_scale**2 * second.base
    return [
        (first.base, (-difference - rest**2) / (2 * rest * scale), 2),
        (second.base, (difference - rest**2) / (2 * rest * other_scale), 2),
    ]


def _principal_condition(
    side: sp.Basic, value: sp.Basic, order: int = 2
) -> sp.Basic | None:
    """The condition on real parameters under which `(side^n)^(1/n)` is `side`, for the
    root of order `n` and the candidate `value` that `side` was computed at: `sp.true`
    or `sp.false` where it holds for all their values or for none, or None if it can't
    be written.

    The principal nth root is zero or has its argument in `(-pi/n, pi/n]`, so that is
    the condition on `side` (see `_principal_alternatives`). With a single parameter the
    condition is solved for it exactly, unless sympy would solve it over one period (see
    `_repeating`), when it is stated as it is; a value of the parameter at which the
    candidate is undefined is not held against it. A `side` that may not be real is
    taken apart into its real and imaginary parts on each side of where its radicand
    changes sign (see `_over_pieces`): `SQRT(x) = a^(1/3) + 1` has `(a^(1/3) + 1)^2`
    for every `a`, the real part of the principal `a^(1/3)` being positive for a
    negative `a` too. Where that fails, a `side` with a root that sympy can't be trusted
    with (see `_odd_root_inside`) leaves the condition undecided.
    """
    parameters = side.free_symbols
    if len(parameters) == 1 and side.is_extended_real is not True:
        (parameter,) = parameters

        def in_range(
            parts: list[tuple[sp.Basic, sp.Basic]], local: sp.Symbol, domain: sp.Set
        ) -> sp.Set | None:
            ((real, imaginary),) = parts
            alternatives = _principal_alternatives(real, imaginary, order)
            if isinstance(alternatives, bool):
                return domain if alternatives else sp.S.EmptySet
            picked = []
            for together in alternatives:
                found = [_solved_within(each, local, domain) for each in together]
                if any(each is None for each in found):
                    return None
                picked.append(sp.Intersection(*found))
            return sp.Union(*picked)

        holds = _over_pieces([side], parameter, in_range)
        if holds is not None:
            return _principal_holding(holds, parameter, value)
        if _odd_root_inside(side, parameter):
            return None
    real, imaginary = side, sp.S.Zero
    if side.has(sp.I):
        real, imaginary = (
            sp.factor(sp.cancel(part))
            for part in sp.expand_complex(side).as_real_imag()
        )
        if sp.Tuple(real, imaginary).has(sp.I, sp.re, sp.im, sp.arg, sp.atan2):
            return None
    alternatives = _principal_alternatives(real, imaginary, order)
    if isinstance(alternatives, bool):
        return sp.true if alternatives else sp.false
    written = sp.Or(*(sp.And(*together) for together in alternatives))
    if len(parameters) != 1:
        return written
    (parameter,) = parameters
    if any(_repeating(each, parameter) for each in written.atoms(Relational)):
        # Solved over one period only (see `_repeating`): stated as it is.
        return _decided_relations(written, parameter, sp.S.Reals)
    try:
        holds = sp.Union(
            *(
                sp.Intersection(
                    *(
                        sp.solveset(relation, parameter, sp.S.Reals)
                        for relation in together
                    )
                )
                for together in alternatives
            )
        )
        if holds.has(sp.ConditionSet):
            return written
        return _principal_holding(holds, parameter, value)
    except Exception:
        return written


def _principal_alternatives(
    real: sp.Basic, imaginary: sp.Basic, order: int
) -> bool | list[tuple[sp.Basic, ...]]:
    """The condition under which the value with the real part `real` and the imaginary
    part `imaginary` is in the range of the principal root of order `order`: True or
    False where it holds for all values of the parameters or for none, and otherwise
    alternatives, each relations that hold together.

    For a real value it is `real >= 0`, whatever the order. A square root has a
    positive real part, or a zero real part and a nonnegative imaginary part; a higher
    root has a positive real part `r` and an imaginary part in `(-r*TAN(pi/n),
    r*TAN(pi/n)]`."""
    if imaginary == 0:
        if real.is_nonnegative is True:
            return True
        if real.is_negative is True:
            return False
        return [(sp.Ge(real, 0, evaluate=False),)]
    if real.is_negative is True:
        return False
    if order == 2:
        if real.is_positive is True:
            return True
        on_axis = (sp.Ge(imaginary, 0, evaluate=False),)
        if real.is_zero is True:
            if imaginary.is_nonnegative is True:
                return True
            if imaginary.is_negative is True:
                return False
            return [on_axis]
        return [
            (sp.Gt(real, 0, evaluate=False),),
            (sp.Eq(real, 0, evaluate=False), *on_axis),
        ]
    slope = sp.tan(sp.pi / order)
    at_zero = (sp.Eq(imaginary, 0, evaluate=False),)
    if real.is_zero is True:
        return [at_zero]
    return [
        (
            sp.Gt(real, 0, evaluate=False),
            sp.Gt(sp.expand(imaginary + slope * real), 0, evaluate=False),
            sp.Le(sp.expand(imaginary - slope * real), 0, evaluate=False),
        ),
        (sp.Eq(real, 0, evaluate=False), *at_zero),
    ]


def _principal_holding(
    holds: sp.Set, parameter: sp.Symbol, value: sp.Basic
) -> sp.Basic:
    """The condition that `parameter` is in `holds`, where `_principal_condition` holds
    for the candidate `value`: `sp.true` where it fails only at values of the parameter
    at which the candidate is undefined, and `sp.false` where it holds nowhere."""
    fails = sp.Complement(sp.S.Reals, holds)
    if isinstance(fails, sp.FiniteSet) and all(
        _undefined_at(value, {parameter: point}) for point in fails.args
    ):
        return sp.true
    if holds is sp.S.EmptySet:
        return sp.false
    return holds.as_relational(parameter)


#: How many `ABS` deep `_sign_guard` splits before giving up.
_SIGN_SPLITS = 3


# SymPy limitation, still in 1.15.0rc3: solveset leaves `log(sqrt(v) - x) - k`, solved for
# v, as an undecided ConditionSet over `(exp(k) + x)**2`, which is a solution exactly
# where `exp(k) + x >= 0`.
def _sign_guard(
    residual: sp.Basic, variable: sp.Symbol, value: sp.Basic
) -> sp.Basic | None:
    """A candidate decided by substitution, split on the signs of `q` where that
    leaves the absolute value of a parameter expression `q`: the candidate itself if
    it is a solution for every sign, the empty set if for none, the candidate under
    the condition on the sign of `q` otherwise, or None if undecided.

    A root of a perfect power of real parameters is an absolute value, so it is the
    sign of the expression under the root that decides whether a candidate of an
    equation in a root of the variable is a solution: `LN(SQRT(v) - x) = k` offers
    `(#e^k + x)^2`, which leaves `LN(ABS(#e^k + x) - x) - k`; that is 0 where `#e^k + x
    >= 0` and nowhere else, so the answer is `IF(#e^k + x >= 0, (#e^k + x)^2)`. Each
    sign is decided exactly, by substituting for a parameter in which `q` is linear;
    an `ABS(q)` in the candidate is written without it under the condition.
    """
    symbols = value.free_symbols | (residual.free_symbols - {variable})
    if value.has(sp.Piecewise) or not value.free_symbols:
        return None
    if any(symbol.is_real is not True for symbol in symbols):
        return None
    try:
        left = residual.xreplace({variable: value})
        left = left.replace(
            lambda e: isinstance(e, sp.Pow)
            and not e.exp.is_integer
            and bool(e.base.free_symbols),
            lambda e: sp.factor(e.base) ** e.exp,
        )
        holds = _zero_by_signs(left, value, _SIGN_SPLITS, None)
    except Exception:
        return None
    if holds is None:
        return None
    if holds is True:
        return value
    if holds is False:
        return sp.S.EmptySet
    absolute, signs = holds
    (inside,) = absolute.args
    condition = {
        frozenset({1}): sp.Gt(inside, 0),
        frozenset({1, 0}): sp.Ge(inside, 0),
        frozenset({0}): sp.Eq(inside, 0),
        frozenset({0, -1}): sp.Le(inside, 0),
        frozenset({-1}): sp.Lt(inside, 0),
        frozenset({1, -1}): sp.Ne(inside, 0),
    }[signs]
    if signs <= {1, 0}:
        value = value.xreplace({absolute: inside})
    elif signs <= {0, -1}:
        value = value.xreplace({absolute: -inside})
    return sp.Piecewise((value, condition))


def _zero_by_signs(
    left: sp.Basic, value: sp.Basic, depth: int, region: sp.Dummy | None
) -> bool | tuple[sp.Abs, frozenset[int]] | None:
    """Whether `left`, the residual at the candidate `value`, is zero for all real
    values of its parameters (True) or for none (False), or the `ABS(q)` in it and the
    signs of `q` (1, 0, -1) for which it is, or None if undecided. `region` is the
    positive dummy standing for the size of an `ABS` split before; it is not split on.
    Where `q` is zero, a part of either that is undefined makes no solution, though the
    whole may evaluate to a number.
    """
    absolutes = sorted(left.atoms(sp.Abs), key=sp.default_sort_key)
    if not absolutes:
        return _zero_decided(left, region)
    if depth == 0:
        return None
    for absolute in absolutes:
        (inside,) = absolute.args
        for parameter in sorted(
            (s for s in inside.free_symbols if not isinstance(s, sp.Dummy)),
            key=sp.default_sort_key,
        ):
            polynomial = _polynomial(sp.expand(inside), parameter)
            if polynomial is None or polynomial.degree() != 1:
                continue
            slope, offset = polynomial.all_coeffs()
            if not slope.is_number or slope.is_zero is not False:
                continue
            break
        else:
            continue
        break
    else:
        return _zero_by_sides(left, absolutes[0]) if len(absolutes) == 1 else None
    found: dict[int, bool] = {}
    for sign in (1, 0, -1):
        size = sp.Dummy("size", positive=True) if sign else None
        point = {parameter: ((sign * size if size else 0) - offset) / slope}
        if not sign and _undefined_at(sp.Tuple(left, value), point):
            found[sign] = False
            continue
        replaced, placed = (
            part.xreplace(point).replace(
                lambda e: isinstance(e, sp.Abs),
                lambda e: sp.Abs(sp.expand(e.args[0])),
            )
            for part in (left, value)
        )
        decided = _zero_by_signs(replaced, placed, depth - 1, size)
        if not isinstance(decided, bool):
            return None
        found[sign] = decided
    signs = frozenset(sign for sign, holds in found.items() if holds)
    if len(signs) == 3:
        return True
    if not signs:
        return False
    return absolute, signs


def _undefined_at(expression: sp.Basic, point: dict[sp.Symbol, sp.Basic]) -> bool:
    """Whether a part of `expression` is undefined at `point`: `x - 2/v^(3/2)` with
    `v` infinite is `x` to sympy."""
    return any(
        part.xreplace(point).has(sp.nan, sp.zoo)
        for part in sp.preorder_traversal(expression)
        if part.free_symbols & point.keys()
    )


def _zero_by_sides(
    left: sp.Basic, absolute: sp.Abs
) -> bool | tuple[sp.Abs, frozenset[int]] | None:
    """`_zero_by_signs` for the one `ABS(q)` in `left`, with no parameter to substitute
    for `q`: each side of zero is decided with `ABS(q)` written as `q` or `-q`, holding
    on the whole side where that is identically zero, and nowhere where it is never
    zero or its zeros are proved to lie on the other side."""
    (inside,) = absolute.args
    found: dict[int, str] = {}
    for sign in (1, -1):
        side = left.xreplace({absolute: sign * inside})
        decided = _zero_decided(side, None)
        if decided is True:
            found[sign] = "all"
        elif decided is False:
            found[sign] = "never"
        elif _zeros_outside(side, sign * inside):
            found[sign] = "outside"
        else:
            return None
    if found[1] == found[-1] == "all":
        return True
    if found[1] == "all":
        return absolute, frozenset({1, 0})
    if found[-1] == "all":
        return absolute, frozenset({0, -1})
    if found[1] == found[-1] == "never":
        return False
    return None


def _zeros_outside(side: sp.Basic, positive: sp.Basic) -> bool:
    """Whether every zero of `side` is proved to make `positive` not positive, by solving
    `side = 0` exactly for one of its parameters."""
    for parameter in sorted(side.free_symbols, key=sp.default_sort_key):
        if _odd_root_inside(side, parameter):
            # Sympy can't be trusted with it (see `_odd_root_inside`).
            zeros = _relation_by_pieces(sp.Eq(side, 0), parameter)
        else:
            zeros = sp.solveset(side, parameter, sp.S.Reals)
        if zeros is sp.S.EmptySet:
            return True
        if isinstance(zeros, sp.FiniteSet) and all(
            positive.xreplace({parameter: zero}).is_positive is False
            for zero in zeros.args
        ):
            return True
    return False


def _zero_decided(left: sp.Basic, region: sp.Dummy | None) -> bool | None:
    """Whether `left`, free of the variable and of `ABS`, is zero for all real values
    of its parameters (True), or for none (False), or None if undecided. A value that
    is undefined is not zero. With `region`, a positive dummy, a solution of `left = 0`
    for it is sought exactly; there being none decides False.
    """
    if left.has(sp.nan, sp.zoo):
        return False
    simplified = sp.simplify(left)
    if simplified.has(sp.nan):
        return None
    if simplified.has(sp.zoo):
        return False
    zero = simplified.is_zero
    if zero is None:
        zero = sp.expand_complex(simplified).is_zero
    if zero is None:
        polar = _polar_powers(simplified)
        if polar != simplified:
            polar = sp.simplify(polar)
            zero = polar.is_zero
            if zero is None:
                zero = sp.expand_complex(polar).is_zero
    if zero is None and sp.im(simplified).is_zero is False:
        zero = False
    if zero is None and region is not None and _no_positive_zero(left, region):
        zero = False
    return zero



#: The largest denominator of `r` that `_polar_powers` tries in an argument `r*pi`.
_ARGUMENT_DENOMINATOR = 60


# SymPy limitation, still in 1.15.0rc3: simplify and is_zero can't decide that `(-1 -
# sqrt(5) + I*sqrt(2)*sqrt(5 - sqrt(5)))**(5/2) - 32` is zero.
def _polar_powers(expression: sp.Basic) -> sp.Basic:
    """`expression` with each non-integer power of a complex constant whose argument is
    a rational multiple of pi written in polar form, `m^e*#e^(#i*e*r*pi)`, the
    principal value, so that the power of the unit evaluates exactly: `(-1 - SQRT(5) +
    #i*SQRT(2)*SQRT(5 - SQRT(5)))^(5/2)` is `4^(5/2)*#e^(2*#i*pi)`, which is 32.

    The candidate `r` is read off the numeric argument, and is used only if the base
    is proved equal to `m*(COS(r*pi) + #i*SIN(r*pi))` exactly: the minimal polynomial
    of the difference is `x`.
    """

    def candidate(power: sp.Basic) -> bool:
        return (
            isinstance(power, sp.Pow)
            and power.exp.is_Rational
            and not power.exp.is_Integer
            and power.base.is_number
            and power.base.is_positive is not True
            and sp.count_ops(power.base) <= 40
        )

    def polar(power: sp.Pow) -> sp.Basic:
        base = power.base
        try:
            real, imaginary = base.as_real_imag()
            modulus = sp.sqrt(sp.expand(real**2 + imaginary**2))
            turns = sp.N(sp.arg(base) / sp.pi, 40)
            ratio = Fraction(str(turns)).limit_denominator(_ARGUMENT_DENOMINATOR)
            turn = sp.Rational(ratio.numerator, ratio.denominator)
            if abs(turns - turn) > 1e-30 or not -1 < turn <= 1:
                return power
            angle = turn * sp.pi
            unknown = sp.Dummy()
            difference = base - modulus * (sp.cos(angle) + sp.I * sp.sin(angle))
            if sp.minimal_polynomial(difference, unknown) != unknown:
                return power
        except Exception:
            return power
        return modulus**power.exp * sp.exp(sp.I * angle * power.exp)

    try:
        return expression.replace(candidate, polar)
    except Exception:
        return expression

# SymPy issue, still in 1.15.0rc3: solveset doesn't see that a variable's coefficient is
# zero, even one `is_zero` decides: `size*(1 - c)` with `c = (sqrt(2) + sqrt(3))**2 - 4 -
# 2*sqrt(6)`, which is 1, gives EmptySet over `Interval.open(0, oo)`, every point of which
# is a solution.
def _no_positive_zero(left: sp.Basic, region: sp.Dummy) -> bool:
    """Whether `left = 0` is proved to have no solution for the positive `region`, by
    solving each of its factors exactly. Solveset takes a coefficient it can't decide
    for nonzero, so a factor free of `region` must be proved nonzero, and a polynomial
    factor must have its leading coefficient proved nonzero: `size*(1 - c)` with `c` a
    power that is 1, though not visibly, has every positive `size` for a zero.
    """
    size = sp.Symbol(region.name, real=True)
    positive = sp.Interval.open(0, sp.oo)
    try:
        factors = sp.Mul.make_args(sp.factor_terms(left.xreplace({region: size})))
        for factor in factors:
            if isinstance(factor, sp.Pow) and factor.exp.is_positive:
                factor = factor.base
            if not factor.has(size):
                if _zero_decided(factor, None) is not False:
                    return False
                continue
            polynomial = _polynomial(factor, size)
            if (
                polynomial is not None
                and _zero_decided(polynomial.LC(), None) is not False
            ):
                return False
            if sp.solveset(factor, size, positive) is not sp.S.EmptySet:
                return False
    except Exception:
        return False
    return True


def _divides_by_zero(
    divisors: tuple[sp.Basic, ...], variable: sp.Symbol, value: sp.Basic
) -> bool:
    """Whether `value` provably zeros one of the equation's divisors. The variable is
    matched by name, which identifies it across Simplify.
    """
    for divisor in divisors:
        try:
            named = {
                symbol: value
                for symbol in divisor.free_symbols
                if getattr(symbol, "name", None) == variable.name
            }
            if not named:
                continue
            if sp.simplify(divisor.xreplace(named)).is_zero is True:
                return True
        except Exception:
            continue
    return False


# SymPy issue, still in 1.15.0rc3: solveset says `1/(x - 1) + 1 - x/(x - 1)`, which is
# zero for every x other than 1, has no solution, over the complexes and over the reals.
# Reported as https://github.com/sympy/sympy/issues/23254, with open PR 30744.
def _cancels(residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `residual` is a rational function that cancels to zero, making the equation
    an identity, like `1/(x - 1) + 1 = x/(x - 1)`, which solveset says has no solution.
    """
    try:
        return bool(residual.is_rational_function(variable)) and sp.cancel(residual) == 0
    except Exception:
        return False


def _within_octants(value: sp.Basic) -> sp.Basic:
    """`value` with each sine and cosine in it at an angle of at most `pi/4`."""
    calls = value.atoms(sp.sin, sp.cos)
    return value.xreplace({call: within_an_octant(call) for call in calls})


def _polynomial(residual: sp.Basic, variable: sp.Symbol) -> sp.Poly | None:
    """`residual` as a polynomial in `variable`, or None if it isn't one."""
    # Sympy takes no conditional for a generator, but first writes out what it holds.
    if any(case.has(variable) for case in residual.atoms(sp.Piecewise)):
        return None
    try:
        return sp.Poly(residual, variable)
    except Exception:
        return None


def _entries(
    found: sp.Set,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
    admissible: Callable[[sp.Basic], bool] = lambda value: True,
    sample: list[sp.Basic] | None = None,
) -> tuple[sp.Basic, ...] | None:
    """A solution set as relations in a stable order, omitting values `admissible`
    rejects, or None if no finite list of relations describes it. `sample` stands for
    the set's families of solutions, as `_members` says.
    """
    if _is_everything(found):
        return (_equated(variable, constants.fresh(), context),)
    values = _members(found, sample)
    if values is None:
        return _ranges(found, variable, context, constants)
    return _answers(variable, [value for value in values if admissible(value)], context)


def _members(
    found: sp.Set, sample: list[sp.Basic] | None = None
) -> list[sp.Basic] | None:
    """The members of a solution set as a finite list, or None.

    Solution families (images of the integers) are listed as members here, where
    `_families_written` can't write them whole, and `within` bounds. `sample`, where
    given, holds members that stand for all of them (see `_sample`); otherwise each
    family contributes one representative near the origin, or `within` bounds its
    members in them.
    """
    if found is sp.S.EmptySet:
        return []
    if isinstance(found, sp.FiniteSet):
        return list(found.args)
    if isinstance(found, sp.Union):
        gathered: dict[sp.Basic, None] = {}
        cores = [_core(piece) for piece in found.args]
        for piece in found.args:
            core = _core(piece)
            if isinstance(core, sp.Intersection) and any(
                part in cores for part in core.args
            ):
                # Part of another piece, whose members stand for it.
                continue
            part = _members(piece, sample)
            if part is None:
                return None
            gathered.update(dict.fromkeys(part))
        if _WITHIN.get() is not None and _too_many(len(gathered)):
            return None
        return list(gathered)
    if isinstance(found, sp.ImageSet) and found.base_sets == (sp.S.Integers,):
        region = _WITHIN.get()
        if region is not None:
            region.periodic = True
            return _members_within(found, region.bounds)
        if sample is not None:
            return list(sample)
        representative = _representative(found)
        return None if representative is None else [representative]
    if isinstance(found, sp.Complement):
        return _remaining(*found.args, sample=sample)
    return None


def _core(piece: sp.Set) -> sp.Set:
    """A piece of a solution set without what it excludes."""
    return piece.args[0] if isinstance(piece, sp.Complement) else piece


def _remaining(
    inside: sp.Set, excluded: sp.Set, sample: list[sp.Basic] | None = None
) -> list[sp.Basic] | None:
    """The members of `inside` that aren't provably members of `excluded`.

    For `SOLVE(1 - 2*m/r = 0, r)` sympy answers `Complement({2*m}, {0})`. Undecidable
    isn't excluded, so the answer is the original's `r = 2*m`.

    Where `_families_written` can't write the families whole, a family minus another,
    as where the equation's divisor vanishes at `2*n*pi`, is represented by the member
    nearest the origin, unless that member is excluded.

    `within` bounds, a family minus numbers is its members in them that are proved not
    to be one of the numbers: `SIN(x)/x = 0` between -4 and 4 is `-pi` and `pi`.

    Families with a `sample` standing for them (see `_sample`) are the sample's members
    not provably excluded: minus families, as where a divisor vanishes, those not
    provably in them; minus numbers, those proved not to be one of them, where that is
    decided for each.
    """
    if sample is not None and _WITHIN.get() is None and inside.has(sp.ImageSet):
        members = _members(inside, sample)
        if members is not None and not isinstance(excluded, sp.FiniteSet):
            return [value for value in members if not _provably_holds(excluded, value)]
        if members is not None and not excluded.free_symbols:
            kept = _not_excluded(members, excluded)
            if kept is not None:
                return kept
    if (
        _WITHIN.get() is not None
        and isinstance(inside, sp.ImageSet)
        and isinstance(excluded, sp.FiniteSet)
        and not excluded.free_symbols
    ):
        members = _members(inside)
        if members is None:
            return None
        kept = []
        for value in members:
            try:
                held = excluded.contains(value)
            except Exception:
                return None
            if held is sp.false:
                kept.append(value)
            elif held is not sp.true:
                return None
        return kept
    if isinstance(inside, sp.ImageSet) and not isinstance(excluded, sp.FiniteSet):
        members = _members(inside)
        if members is None or any(_provably_holds(excluded, value) for value in members):
            return None
        return members
    if not isinstance(inside, sp.FiniteSet) or not isinstance(excluded, sp.FiniteSet):
        return None
    return [value for value in inside.args if not _provably_holds(excluded, value)]


def _not_excluded(members: list[sp.Basic], excluded: sp.Set) -> list[sp.Basic] | None:
    """The `members` that `excluded` provably doesn't contain, or None if that isn't
    decided for each of them."""
    kept = []
    for value in members:
        try:
            held = excluded.contains(value)
        except Exception:
            return None
        if held is sp.false:
            kept.append(value)
        elif held is not sp.true:
            return None
    return kept


def _provably_holds(excluded: sp.Set, value: sp.Basic) -> bool:
    """Whether `excluded` provably contains `value`; only sympy's boolean true counts."""
    try:
        return excluded.contains(value) is sp.true
    except Exception:
        return False


#: The indices at which a family is sampled, nearest the origin first. Two periods each
#: way suffice to find the member nearest zero: no family's step exceeds its period, so
#: a third would only be further out.
_NEARBY = (0, -1, 1, -2, 2)


def _representative(family: sp.ImageSet) -> sp.Basic | None:
    """The member of one solution family nearest the origin, for a family that isn't
    written whole (see `_families_written`) and that `_sample` gives no members of: for
    the family `2*n*pi + 3*pi/2` it is `-pi/2`. A family that can't be compared
    numerically is sampled at zero."""
    members = []
    for index in _NEARBY:
        try:
            members.append(family.lamda(index))
        except Exception:
            continue
    if not members:
        return None
    return min(members, key=_distance)


# -- families of solutions ----------------------------------------------------------


#: The integer a family of solutions is found with, `offset + step*n`, until the answer
#: writes it with its arbitrary integer (see `_integer_of`).
_FAMILY_INDEX = sp.Dummy("n", integer=True)


@dataclass(frozen=True)
class _Family:
    """The solutions `offset + step*n` of a periodic equation, one for each integer `n`.
    The step is not zero."""

    offset: sp.Basic
    step: sp.Basic

    def member(self, index: sp.Basic = _FAMILY_INDEX) -> sp.Basic:
        return self.offset + self.step * index


def _families_written(
    found: sp.Set,
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
    divisors: tuple[sp.Basic, ...],
    real: bool,
    admissible: Callable[[sp.Basic], bool],
) -> tuple[sp.Basic, ...] | None:
    """The solutions of a periodic equation `residual = 0` without bounds, as its whole
    families, each `x = offset + step*@n1` with the answer's arbitrary integer; None
    where they can't be stated exactly, for the caller to list members of them.

    Derive 6.1 lists a sample of the members near the origin instead, as its help says:
    "Since Derive has no way to represent an infinite number of disjuncts, the solve
    commands and functions return a representative sample of several solutions near
    the origin." Its author added an arbitrary integer for this to the version after
    6.10, which wasn't released (Derive Newsletter #59, 2005, pp. 40-41: `SIN(x) = 0`,
    which "used to give x = -pi OR x = pi OR x = 0", "will now give x = pi*#Z"). The
    TI-Nspire writes the integer as a bold n1; it is `@n1` here, like Derive's arbitrary
    constant `@1`.

    The families of an equation in SIN, COS, TAN or the exponential of a linear
    argument are known exactly (see `_kernel_families`), whatever sympy finds, which
    for `x*TAN(x) = 0` is 0 alone: each member solves the numerator by an identity.
    Those of any other equation are sympy's, less any proved to fail at every member
    (`_fails_along`), as a single candidate sympy offers is kept unless proved to
    fail. Either way a family is checked for the members the equation is undefined at
    (see `_undefined_along`), by the standard a single solution is: it is dropped
    where a denominator is proved zero at every member, and kept where one vanishes
    only for some values of the parameters; members proved to be the ones it is
    undefined at are left out by a condition. A family that meets a value sympy's
    solution set leaves out in only some members, or that this can't be decided for,
    is no family the notation writes, and neither is one under `real` whose step is
    imaginary and whose one possibly real member isn't known (see `_real_members`).
    Families that together make one with a shorter step are merged into it
    (`_merged_families`), as `2*n*pi` and `pi + 2*n*pi` into `n*pi`, and a solution
    that is a member of a family is left in it.

    Derive 6.10 gives `x = ±inf OR x = -pi OR x = pi` for `SOLVE(SIN(x)/x = 0, x)`.
    Rederive gives `x = IF(@n1 /= 0, pi*@n1)`, without `x = ±inf`: `inf` is not a value
    `x` can take, as for `SOLVE(1/x = 0, x)` (see `unsatisfiable`).
    """
    if _WITHIN.get() is not None or not _elementary_in(residual, variable):
        return None
    kernel = _kernel_families(residual, variable)
    if kernel is None and not found.has(sp.ImageSet):
        return None
    singular = _singular_parts(residual, variable)
    if singular is None:
        return None
    points: list[sp.Basic] = []
    if kernel is not None:
        families, others = kernel
        for factor in others:
            solved = _equation(
                factor, variable, context, None, divisors, constants, real
            )
            for entry in solved:
                if not (
                    isinstance(entry, sp.Equality)
                    and entry.lhs == variable
                    and not entry.rhs.has(variable, sp.Piecewise, *constants.minted)
                ):
                    return None
                points.append(entry.rhs)
    else:
        parts = _set_families(found)
        if parts is None:
            return None
        families, points = parts
        rewritten = _in_sines(residual)
        families = [
            family
            for family in families
            if not _fails_along(rewritten, variable, family)
        ]
        guarded = [
            _guarded(
                residual,
                variable,
                value,
                principal=context.branch is not Branch.ANY,
                real=real,
            )
            for value in points
        ]
        if any(value is not None and value is not point for value, point in zip(
            guarded, points, strict=True
        )):
            # A solution under a condition is no plain member of the answer.
            return None
        points = [value for value in points if value is not None and admissible(value)]
    samples = Converter(context).samples

    def defined(zero: dict[sp.Symbol, sp.Basic]) -> bool | None:
        return _defined_with(residual, divisors, zero, samples)

    kept: list[_Family] = []
    excluded: list[sp.Basic] = []
    for family in families:
        # A pole of an inverse, e.g. ATAN(#i), gives no finite member.
        if _unbounded_side(family.member()):
            continue
        undefined = _undefined_along(family, variable, singular, divisors)
        if undefined is None:
            return None
        if undefined is True:
            continue
        excluded.extend(undefined)
        if real:
            parts = _real_members(family, defined)
            if parts is None:
                return None
            for part in parts:
                if isinstance(part, _Family):
                    kept.append(part)
                else:
                    points.append(part)
            continue
        kept.append(family)
    points = [
        value
        for value in dict.fromkeys(points)
        if not any(_vanishes_at(part, variable, value) is True for part in singular)
        and not (real and _imaginary(value))
        and value not in excluded
    ]
    kept, points = _merged_families(kept, points)
    if not kept:
        # No family is left: the solutions are the points, as for any equation.
        return _answers(variable, points, context) if points else ()
    integer = _integer_of(variable)
    values = []
    for family in kept:
        member = family.member(integer)
        conditions = []
        for value in excluded:
            index = _rational_ratio(value - family.offset, family.step)
            if index is not None:
                if index.denominator == 1:
                    conditions.append(sp.Ne(integer, int(index)))
            elif value.free_symbols - family.member().free_symbols:
                # A member for some values of the parameters only.
                if _place_in(value, family) is not False:
                    conditions.append(_relation(sp.Ne, member, value))
            elif _place_in(value, family) is not False:
                return None
        if conditions:
            # A family less some of its members, where the equation is undefined:
            # `SIN(x)/x = 0` is `IF(@n1 /= 0, pi*@n1)`, as a solution that holds under
            # a condition is written.
            member = sp.Piecewise((member, sp.And(*conditions)))
        values.append(member)
    return _answers(variable, [*points, *values], context)


#: The functions of the variable whose equations `_families_written` writes families
#: of: those whose only singularities are where a denominator or the argument of a
#: logarithm vanishes, which `_singular_parts` finds.
_FAMILY_FUNCTIONS = (
    sp.sin,
    sp.cos,
    sp.tan,
    sp.cot,
    sp.sec,
    sp.csc,
    sp.exp,
    sp.log,
    sp.sinh,
    sp.cosh,
)


def _elementary_in(residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether every function of `variable` in `residual` is one of
    `_FAMILY_FUNCTIONS`, and every power of it has a rational exponent."""
    for call in residual.atoms(sp.Function):
        if call.has(variable) and not isinstance(call, _FAMILY_FUNCTIONS):
            return False
    for power in residual.atoms(sp.Pow):
        if power.base.has(variable) and not power.exp.is_Rational:
            return False
    return True


def _in_sines(expression: sp.Basic) -> sp.Basic:
    """`expression` with TAN, COT, SEC and CSC written in SIN and COS, which shows
    their poles as the zeros of denominators."""
    return expression.replace(
        lambda part: isinstance(part, (sp.tan, sp.cot, sp.sec, sp.csc)),
        lambda part: _IN_COSINE_AND_SINE[type(part)](
            sp.cos(*part.args), sp.sin(*part.args)
        ),
    )


# SymPy issue, still in 1.15.0rc3: with `n` an integer symbol, `tan(pi/2 + pi*n)` and
# `tan(pi/2 + 2*pi*n)` evaluate to 0, where TAN has a pole at every member, so the
# substitution `_along` does would take a family on the poles for zeros of TAN. The
# poles of TAN, COT, SEC and CSC are read off their arguments here instead, as zeros
# of COS and SIN, which evaluate correctly, and `_fails_along` substitutes into the
# equation written in SIN and COS.
def _singular_parts(residual: sp.Basic, variable: sp.Symbol) -> list[sp.Basic] | None:
    """What makes `residual`, an equation in `_FAMILY_FUNCTIONS` of `variable`,
    undefined where it vanishes: each base in the variable of a power with a negative
    exponent, the COS of the argument of a TAN or SEC and the SIN of that of a COT or
    CSC, and each argument of a logarithm; None if a power's sign can't be told.

    They are read off the equation as it is, since `TAN(x)*COS(x)` written in SIN and
    COS would cancel to `SIN(x)`, which is defined where `TAN(x)` isn't."""
    parts: list[sp.Basic] = []

    def add(part: sp.Basic) -> None:
        if part not in parts:
            parts.append(part)

    for power in residual.atoms(sp.Pow):
        if not power.base.has(variable):
            continue
        negative = power.exp.is_negative
        if negative is None:
            return None
        if negative:
            add(power.base)
    for call in residual.atoms(sp.tan, sp.sec, sp.cot, sp.csc, sp.log):
        if not call.has(variable):
            continue
        (argument,) = call.args
        if isinstance(call, (sp.tan, sp.sec)):
            add(sp.cos(argument))
        elif isinstance(call, (sp.cot, sp.csc)):
            add(sp.sin(argument))
        else:
            add(argument)
    return parts


def _kernel_families(
    residual: sp.Basic, variable: sp.Symbol
) -> tuple[list[_Family], list[sp.Basic]] | None:
    """The families of the solutions of `residual = 0`, where every factor of its
    numerator in a periodic function of `variable` is an equation `F(u) = c` that
    `_factor_families` solves, and the factors that are in none; None otherwise.

    The equations are those `_sample` gives members of, reduced to equations `F(u) =
    c` the same way. A factor in no periodic function is solved as an equation of its
    own, and the equation is defined at its solutions only where it is checked to be.

    Derive 6.10 gives `t = pi*SIGN(a)/2 - ASIN((x - a)/(2*ABS(a))) + 4*pi/3 OR t =
    pi*SIGN(a)/2 - ASIN((x - a)/(2*ABS(a))) - 2*pi/3 OR t = pi*SIGN(a)/2 + ASIN((x -
    a)/(2*ABS(a))) + pi/3` for `SOLVE(x = a - a*COS(t) - SQRT(3)*a*SIN(t), t)`.
    Simplify writes the equation in `SIN(t + pi/6)`, and Rederive gives the families
    of that equation, `t = -ASIN(1/2 - x/(2*a)) + 2*pi*@n1 + 5*pi/6 OR t = ASIN(1/2
    - x/(2*a)) + 2*pi*@n1 - pi/6`. Derive's members are members of these for `a < 0`;
    for `a > 0` two of Derive's are of one family, `2*pi` apart, so which members it
    lists depends on the sign of `a`. Rederive's form is simpler, and its families are
    those of a SIN equation for either sign.
    """
    residual = residual.replace(
        lambda part: isinstance(part, (sp.sec, sp.csc, sp.cot)),
        lambda part: _IN_COSINE_AND_SINE[type(part)](
            sp.cos(*part.args), sp.sin(*part.args)
        ),
    )
    whole = None if residual.is_Mul else _factor_families(residual, variable)
    if whole is not None:
        # The equation as written where it is one in a single function: `x + #e^(-y)` is
        # solved through `#e^(-y) = -x`, not its numerator's `#e^y = -1/x`.
        return whole, []
    try:
        numerator = sp.fraction(sp.together(residual))[0]
        factors = [factor for factor, _ in sp.factor_list(numerator)[1]]
    except Exception:
        return None
    families: list[_Family] = []
    others: list[sp.Basic] = []
    for factor in factors:
        if not factor.has(variable):
            continue
        if not _in_periodic_function(factor, variable):
            others.append(factor)
            continue
        found = _factor_families(factor, variable)
        if found is None:
            return None
        families.extend(found)
    if not families:
        return None
    return families, others


def _factor_families(factor: sp.Basic, variable: sp.Symbol) -> list[_Family] | None:
    """The families of the solutions of `factor = 0`, where it is an equation that
    `_factor_members` reduces to equations `F(u) = c` with `u` linear in `variable`,
    or None.

    The solutions in `u` are those `_principal_families` gives; with `u = a*x + b`, a
    family `p + s*n` of them is `(p - b)/a + s/a*n` in `x`. The coefficient `a` may be
    a parameter, as in `SIN(k*x) = 1/2`.
    """
    kernels = _kernels(factor, variable)
    if kernels is None:
        return None
    families: list[_Family] = []
    for function, argument, value in kernels:
        slope = sp.diff(argument, variable)
        offset = sp.expand(argument - slope * variable)
        if slope.has(variable) or offset.has(variable) or slope.is_zero is True:
            return None
        for principal, period in _principal_families(function, value):
            families.append(
                _Family(
                    sp.expand_mul((principal - offset) / slope),
                    sp.expand_mul(period / slope),
                )
            )
    return families


def _kernels(
    factor: sp.Basic, variable: sp.Symbol
) -> list[tuple[type, sp.Basic, sp.Basic]] | None:
    """The equations `F(u) = c` that `factor = 0` holds exactly where one of does, each
    as `(F, u, c)`, or None where it isn't of a form `_factor_members` knows: a
    polynomial in one call `F(u)` of SIN, COS, TAN or the exponential, each of its
    roots an equation, or `a*SIN(u) + b*COS(u) + c` as `_sine_and_cosine` says. A
    power `b^u` of a positive number or a parameter is `#e^(u*LN(b))`."""
    rewritten = factor.replace(
        lambda part: (
            part.is_Pow
            and part.exp.has(variable)
            and not part.base.has(variable)
            and (part.base.is_positive is True or not part.base.is_number)
        ),
        lambda part: sp.exp(part.exp * sp.log(part.base)),
    )
    calls = {
        call
        for call in rewritten.atoms(TrigonometricFunction, sp.exp)
        if call.has(variable)
    }
    if any(not isinstance(call, _SAMPLED_FUNCTIONS) for call in calls) or any(
        power.exp.has(variable) for power in rewritten.atoms(sp.Pow)
    ):
        return None
    if len(calls) == 1:
        (call,) = calls
        unknown = sp.Dummy("u")
        written = rewritten.xreplace({call: unknown})
        if written.has(variable):
            return None
        polynomial = _polynomial(written, unknown)
        if polynomial is None or polynomial.degree() < 1:
            return None
        roots = _values(written, unknown)
        if not isinstance(roots, sp.FiniteSet):
            return None
        return [(type(call), call.args[0], root) for root in roots.args]
    kernel = _sine_and_cosine(rewritten, calls, variable)
    return None if kernel is None else [kernel]


def _principal_families(
    function: type, value: sp.Basic
) -> list[tuple[sp.Basic, sp.Basic]]:
    """The families of the solutions of `function(u) = value`, each as its principal
    member and its step, by the identities that hold for every complex `value`:

    - SIN: `ASIN(c) + 2*n*pi` and `pi - ASIN(c) + 2*n*pi`;
    - COS: `ACOS(c) + 2*n*pi` and `-ACOS(c) + 2*n*pi`;
    - TAN: `ATAN(c) + n*pi`, none where `c` is `#i` or `-#i`, at which it has no value;
    - the exponential: `LN(c) + 2*n*pi*#i`, none where `c` is 0.

    Where `value` is the function of some `w` itself, `w` takes the place of the
    inverse: `SIN(x) = SIN(y)` is `x = y + 2*n*pi` or `x = pi - y + 2*n*pi`, which the
    identities give for every `y`, where `ASIN(SIN(y))` is `y` only between `-pi/2`
    and `pi/2`. The principal value is the one Derive writes (see `_sampled_members`).
    """
    turn = 2 * sp.pi
    if isinstance(value, function) and function is not sp.exp:
        (principal,) = value.args
    elif function is sp.exp and isinstance(value, sp.exp):
        principal = value.args[0]
    elif function is sp.sin:
        principal = arc_off_the_line(sp.asin(value))
    elif function is sp.cos:
        principal = arc_off_the_line(sp.acos(value))
    elif function is sp.tan:
        principal = arctangent(value)
        if principal.has(sp.oo, sp.zoo, sp.nan):
            return []
    else:
        if value.is_zero:
            return []
        principal = sp.log(value)
    if function is sp.sin:
        return [(principal, turn), (sp.pi - principal, turn)]
    if function is sp.cos:
        return [(principal, turn), (-principal, turn)]
    if function is sp.tan:
        return [(principal, sp.pi)]
    return [(principal, turn * sp.I)]


def _set_families(found: sp.Set) -> tuple[list[_Family], list[sp.Basic]] | None:
    """The families and the single solutions of a solution set sympy gives, or None
    where it is anything but a union of them, each perhaps less some values that are
    proved to be in none of its families or in all of a family's members."""
    if found is sp.S.EmptySet:
        return [], []
    if isinstance(found, sp.FiniteSet):
        return [], list(found.args)
    if isinstance(found, sp.ImageSet):
        family = _from_image(found)
        return None if family is None else ([family], [])
    if isinstance(found, sp.Union):
        families: list[_Family] = []
        points: list[sp.Basic] = []
        for piece in found.args:
            parts = _set_families(piece)
            if parts is None:
                return None
            families.extend(parts[0])
            points.extend(parts[1])
        return families, points
    if isinstance(found, sp.Complement):
        inside, excluded = found.args
        parts = _set_families(inside)
        if parts is None:
            return None
        families = []
        for family in parts[0]:
            outside = _outside_of(excluded, family)
            if outside is None:
                return None
            if outside:
                families.append(family)
        points = []
        for value in parts[1]:
            if _provably_holds(excluded, value):
                continue
            if isinstance(excluded, sp.FiniteSet):
                kept = _not_excluded([value], excluded)
                if kept is None:
                    return None
                points.extend(kept)
            else:
                points.append(value)
        return families, points
    return None


def _from_image(image: sp.ImageSet) -> _Family | None:
    """The family a sympy image of the integers is, where it is linear in the integer,
    with the offset simplified as a solution is written."""
    if image.base_sets != (sp.S.Integers,):
        return None
    (index,) = image.lamda.variables
    member = image.lamda.expr
    try:
        step = sp.expand(member.diff(index), log=False)
        offset = sp.expand(member.xreplace({index: sp.S.Zero}), log=False)
    except Exception:
        return None
    if step.has(index) or step.is_zero is not False:
        return None
    # As a solution is written (see `_equated`): sympy gives `pi/10` as the arctangent
    # of a nest of radicals, which no ratio to the step shows rational.
    if offset.has(sp.atan):
        offset = sp.expand(offset.replace(sp.atan, arctangent), log=False)
    return _Family(offset, step)


def _outside_of(excluded: sp.Set, family: _Family) -> bool | None:
    """True where no member of `family` is in `excluded`, False where every member
    is, None where that isn't decided or only some members are."""
    pieces = excluded.args if isinstance(excluded, sp.Union) else (excluded,)
    images = []
    for piece in pieces:
        if isinstance(piece, sp.FiniteSet):
            for value in piece.args:
                place = _place_in(value, family)
                if place is not False:
                    return None
        elif isinstance(piece, sp.ImageSet):
            image = _from_image(piece)
            if image is None:
                return None
            images.append(image)
        elif piece is not sp.S.EmptySet:
            return None
    if not images:
        return True
    lattice = _lattice([family, *images])
    if lattice is None:
        return None
    _, _, _, residues = lattice
    own, others = residues[0], set().union(*residues[1:])
    if not own & others:
        return True
    if own <= others:
        return False
    return None


def _place_in(value: sp.Basic, family: _Family) -> bool | None:
    """Whether `value` is proved a member of `family` (True) or proved not one
    (False), or None."""
    try:
        index = sp.simplify((value - family.offset) / family.step)
    except Exception:
        return None
    return _is_integer(index) if index.is_number else index.is_integer


def _fails_along(residual: sp.Basic, variable: sp.Symbol, family: _Family) -> bool:
    """Whether `residual` is proved nonzero at every member of `family`."""
    value = _along(residual, variable, family)
    if value is None:
        return False
    try:
        return sp.simplify(value).is_zero is False
    except Exception:
        return False


def _along(
    expression: sp.Basic, variable: sp.Basic, family: _Family
) -> sp.Basic | None:
    """`expression` at the members of `family`, with the arguments of its periodic
    functions multiplied out, so that the multiples of their periods come off: `SIN(x)`
    at `pi/6 + 2*n*pi` is `1/2`."""
    try:
        value = expression.xreplace({variable: family.member()})
        return value.replace(
            lambda part: isinstance(part, (TrigonometricFunction, sp.exp))
            and part.has(_FAMILY_INDEX),
            lambda part: part.func(*(sp.expand(argument) for argument in part.args)),
        )
    except Exception:
        return None


def _undefined_along(
    family: _Family,
    variable: sp.Symbol,
    singular: list[sp.Basic],
    divisors: tuple[sp.Basic, ...],
) -> list[sp.Basic] | bool | None:
    """The members of `family` at which the equation is undefined, where one of the
    `singular` parts or of the `divisors` vanishes: a list of them, True where it is
    undefined at every member, None where that isn't decided. A member may be one for
    some values of the parameters only, as `a` is of `n*pi` (see `_zeros_along`)."""
    parts = list(singular)
    for divisor in divisors:
        named = {
            symbol: variable
            for symbol in divisor.free_symbols
            if getattr(symbol, "name", None) == variable.name
        }
        if named:
            parts.append(divisor.xreplace(named))
    excluded: list[sp.Basic] = []
    for part in parts:
        zeros = _zeros_along(part, variable, family)
        if zeros is None or zeros is True:
            return zeros
        for index in zeros:
            member = sp.expand(family.member(index), log=False)
            if member not in excluded:
                excluded.append(member)
    return excluded


def _zeros_along(
    part: sp.Basic, variable: sp.Symbol, family: _Family
) -> list[sp.Basic] | bool | None:
    """The `n` at whose members `part` vanishes: a list, empty where it is nonzero at
    every member, True where it vanishes at every one, None where that isn't decided.

    A value that doesn't depend on the member is decided as for a single solution:
    it vanishes only where it is proved zero. Otherwise it must be proved nonzero, or
    be a polynomial in the integer, whose roots are the integers it vanishes at where
    they are proved integers or proved not to be. A root that depends on the
    parameters is listed too: `x - a` vanishes on `n*pi` at `n = a/pi`, a member
    where `a` is a multiple of `pi`.
    """
    value = _along(part, variable, family)
    if value is None or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    try:
        if value.has(_FAMILY_INDEX):
            if value.is_zero is False:
                return []
            value = sp.simplify(value)
        # A factor in the integer that is never zero, as `(-1)^n`, doesn't count:
        # `COS(x)` on `y + n*pi` is `(-1)^n*COS(y)`, zero only where `COS(y)` is.
        value = sp.Mul(
            *(
                factor
                for factor in sp.Mul.make_args(value)
                if not (factor.has(_FAMILY_INDEX) and factor.is_zero is False)
            )
        )
        if not value.has(_FAMILY_INDEX):
            return sp.simplify(value).is_zero is True or []
        if value.is_zero is False:
            return []
        polynomial = sp.Poly(value, _FAMILY_INDEX)
        roots = sp.roots(polynomial)
    except Exception:
        return None
    if sum(roots.values()) != polynomial.degree():
        return None
    zeros = []
    for root in roots:
        if root.free_symbols:
            zeros.append(root)
            continue
        integer = _is_integer(root)
        if integer is None:
            return None
        if integer:
            zeros.append(root)
    return zeros


def _is_integer(value: sp.Basic) -> bool | None:
    """Whether the number `value` is an integer, as sympy decides it or, for a real
    number, an enclosure proves it strictly between two integers: `(1 - pi)/(2*pi)`
    is not one. None where undecided."""
    integer = value.is_integer
    if integer is not None:
        return integer
    if _imaginary(value):
        return False
    low, high = proved_floor(value), proved_ceiling(value)
    if low is not None and high is not None and low != high:
        return False
    return None


def _real_members(
    family: _Family, defined: _Defined
) -> list[_Family | sp.Basic] | None:
    """What of `family` may be real, for a solve over the reals: the family where its
    step is real wherever it is defined, as `2*pi/k` is, and its offset not proved
    non-real, nothing where the offset is, and
    where the step is imaginary the one member that may be real, every other being
    proved to have an imaginary component; None where that member isn't known.

    With a number for an offset, that member is the one whose imaginary parts cancel,
    if any: `#e^x = 2` has `LN(2)` alone. Otherwise the offset must be a principal
    logarithm plus a real number, over the step's `2*pi*#i` (see
    `_within_half_a_turn`): the imaginary part of a principal logarithm is in `(-pi,
    pi]`, so a whole turn added or taken leaves a nonzero imaginary part, whatever the
    parameters are, and `#e^x = a` has `LN(a)` alone, as Derive 6.1 answers it. That
    member stays, being real for some values of `a`, and the answer states which (see
    `_real_where`). A step with a parameter qualifies where it is real, and nonzero
    wherever the equation is defined, which `defined` says: `#e^(k*x) = a` has the step
    `2*#i*pi/k` and `#e^(x/k) = a` the step `2*#i*pi*k`, zero only at `k = 0`, where
    the equation is undefined, and they have `LN(a)/k` and `k*LN(a)` alone."""
    step, offset = family.step, family.offset
    if _real_wherever(step, defined):
        return [] if _imaginary(offset) else [family]
    turning = step / sp.I
    if not (
        _real_wherever(turning, defined)
        and _vanishing_where_defined(turning, defined) is sp.false
    ):
        return None
    if offset.free_symbols:
        return [offset] if _within_half_a_turn(offset, turning) else None
    real_part, imaginary_part = _coordinates(offset)
    if imaginary_part is None or not turning.is_number:
        return None
    only = sp.simplify(-imaginary_part / turning)
    if not only.is_Rational:
        return None
    return [family.member(only)] if only.is_Integer else []


def _within_half_a_turn(offset: sp.Basic, turning: sp.Basic) -> bool:
    """Whether the imaginary part of `offset` is proved within half of `turning` of
    zero, more than half a turn down and at most half a turn up: where `offset`
    times `2*pi/turning` is a real number, or a principal logarithm plus one, whose
    imaginary part is in `(-pi, pi]`. `LN(a)/LN(2)` is, with a turning of
    `2*pi/LN(2)`."""
    try:
        scaled = sp.expand(offset * 2 * sp.pi / turning, log=False)
    except Exception:
        return False
    logarithms = [
        term for term in sp.Add.make_args(scaled) if isinstance(term, sp.log)
    ]
    rest = scaled - sp.Add(*logarithms)
    return len(logarithms) <= 1 and rest.is_extended_real is True


#: The most residues of a family's period that `_lattice` keeps families on: more
#: than any merge of an ordinary equation's families needs.
_LATTICE = 720


def _lattice(
    families: Sequence[_Family],
) -> tuple[sp.Basic, sp.Basic, int, list[set[int]]] | None:
    """The common lattice of `families`, whose steps and offsets differ by rational
    multiples of one another's, proved exactly: the offset `o` and unit `u` of a
    lattice of `D` residues, and the residues of each family, so that a family is the
    numbers `o + (r + D*n)*u` for its residues `r`. None where the families aren't so
    related or need more than `_LATTICE` residues."""
    first = families[0]
    ratios: list[tuple[Fraction, Fraction]] = []
    for family in families:
        step = _rational_ratio(family.step, first.step)
        shift = _rational_ratio(family.offset - first.offset, first.step)
        if step is None or shift is None or step == 0:
            return None
        ratios.append((shift, abs(step)))
    denominator = math.lcm(*(part.denominator for pair in ratios for part in pair))
    shifts = [int(shift * denominator) for shift, _ in ratios]
    steps = [int(step * denominator) for _, step in ratios]
    grain = math.gcd(*shifts, *steps)
    period = math.lcm(*steps)
    size = period // grain
    if size > _LATTICE:
        return None
    residues = []
    for shift, step in zip(shifts, steps, strict=True):
        start, stride = shift // grain, step // grain
        residues.append({(start + stride * j) % size for j in range(size // stride)})
    unit = first.step * sp.Rational(grain, denominator)
    return first.offset, unit, size, residues


def _rational_ratio(numerator: sp.Basic, denominator: sp.Basic) -> Fraction | None:
    """`numerator/denominator` where it is proved a rational number, or None."""
    try:
        ratio = sp.cancel(sp.expand(numerator / denominator, log=False))
        if not ratio.is_Rational:
            ratio = sp.simplify(ratio)
    except Exception:
        return None
    if not ratio.is_Rational:
        return None
    return Fraction(int(ratio.p), int(ratio.q))


def _merged_families(
    families: list[_Family], points: list[sp.Basic]
) -> tuple[list[_Family], list[sp.Basic]]:
    """The families with those that together make up families of a shorter step
    merged into them, the same family listed once, each written with its member
    nearest the origin, and the `points` that are in none of them.

    The families are merged on their common lattice (see `_lattice`), as few as
    cover their members: `SIN(x)*COS(x) = 0` has `n*pi` and `pi/2 + n*pi`, which are
    `n*pi/2`; of the six families sympy gives `SIN(2*x) = COS(3*x)`, each with a step
    of `2*pi`, five are `pi/10 + 2*n*pi/5`, the sixth `-pi/2 + 2*n*pi`, as Derive 6.10
    lists its members. Families whose offsets don't differ by a rational multiple of
    their steps, as `ASIN(a)` and `pi - ASIN(a)`, stay apart."""
    classes: list[list[_Family]] = []
    for family in families:
        for members in classes:
            if _lattice([*members, family]) is not None:
                members.append(family)
                break
        else:
            classes.append([family])
    merged: list[_Family] = []
    for members in classes:
        covered = _covered(members) if len(members) > 1 else members
        for family in covered:
            written = _normalized(family)
            if written not in merged:
                merged.append(written)
    kept = [
        value
        for value in points
        if not any(_place_in(value, family) is True for family in merged)
    ]
    return merged, kept


def _covered(members: list[_Family]) -> list[_Family]:
    """Families of one lattice (see `_lattice`) as the fewest families with the same
    members that a greedy cover finds, the longest runs first."""
    lattice = _lattice(members)
    if lattice is None:
        return members
    offset, unit, size, residues = lattice
    left = set().union(*residues)
    counts = [count for count in range(size, 0, -1) if size % count == 0]
    covered = []
    for count in counts:
        stride = size // count
        for start in sorted(left):
            if start >= stride and count > 1:
                break
            run = {(start + stride * j) % size for j in range(count)}
            if run <= left:
                left -= run
                covered.append(_Family(offset + start * unit, stride * unit))
    return covered


def _normalized(family: _Family) -> _Family:
    """`family` with a step that is written without a leading minus, positive where it
    is a real or imaginary number, and its offset the member nearest the origin (see
    `_nearest`)."""
    step = family.step
    if step.could_extract_minus_sign():
        step = -step
    return _Family(_nearest(family.offset, step), step)


def _nearest(offset: sp.Basic, step: sp.Basic) -> sp.Basic:
    """The member of the family `offset + step*n` to write it with: the one whose
    terms that are rational multiples of the step add up to more than half a step down
    and at most half a step up. `3*pi/2 + 2*n*pi` is written with `-pi/2`, `pi + 2*n*pi`
    with `pi`, and `5*pi/6 + 1 + 2*n*pi` with `5*pi/6 + 1`, the member of the principal
    value `pi/6` of the SIN it solves, though `1 - 7*pi/6` is nearer the origin."""
    multiple = Fraction(0)
    for term in sp.Add.make_args(sp.expand(offset, log=False)):
        ratio = _rational_ratio(term, step)
        if ratio is not None:
            multiple += ratio
    shift = -math.ceil(multiple - Fraction(1, 2))
    return sp.expand(offset + shift * step, log=False) if shift else offset


#: How many members of the solutions of `F(u) = c` a solve without bounds lists.
_SAMPLED = 3

#: The functions `F` whose equations `F(u) = c` `_sample` gives members of.
_SAMPLED_FUNCTIONS = (sp.sin, sp.cos, sp.tan, sp.exp)


def _sample(residual: sp.Basic, variable: sp.Symbol) -> list[sp.Basic] | None:
    """The members that stand for the families of solutions of `residual = 0` in a solve
    without bounds that can't write them whole (see `_families_written`), as Derive 6.10
    lists them, or None where the equation isn't of a form whose members are known.

    Derive lists three members of the solutions of each equation `F(u) = c`, where `F` is
    SIN, COS, TAN or the exponential and `u` is linear in the variable; `_sampled_members`
    says which. An equation is reduced to such equations through the factors of its
    numerator, each solved on its own (`SIN(x)*COS(x) = 0` gives the members of both),
    and through a polynomial in one such function, whose roots are found first
    (`SIN(x)^2 = 1/4` gives those of `SIN(x) = 1/2` and of `SIN(x) = -1/2`). SEC, CSC
    and COT are written in COS and SIN first. A factor without the variable in a
    periodic function adds nothing here: its solutions are not families. Each member
    solves its factor by an identity that holds for every value of `c`, and one where
    the equation's denominator provably vanishes is dropped.
    """
    residual = residual.replace(
        lambda part: isinstance(part, (sp.sec, sp.csc, sp.cot)),
        lambda part: _IN_COSINE_AND_SINE[type(part)](
            sp.cos(*part.args), sp.sin(*part.args)
        ),
    )
    whole = None if residual.is_Mul else _factor_members(residual, variable)
    try:
        numerator, denominator = sp.fraction(sp.together(residual))
        factors = [factor for factor, _ in sp.factor_list(numerator)[1]]
    except Exception:
        return None
    if whole is not None:
        # The equation as written where it is one in a single function: `x + #e^(-y)` is
        # solved through `#e^(-y) = -x`, not its numerator's `#e^y = -1/x`.
        factors = []
    members: list[sp.Basic] = list(whole or [])
    for factor in factors:
        if not _in_periodic_function(factor, variable):
            continue
        found = _factor_members(factor, variable)
        if found is None:
            return None
        members.extend(value for value in found if value not in members)
    if denominator.has(variable):
        members = [
            value
            for value in members
            if _vanishes_at(denominator, variable, value) is not True
        ]
    return members


def _one_period(found: sp.Set, residual: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `found` is a finite list of solutions of `residual = 0`, an equation in a
    single periodic function that `_sample` gives members of, each solution
    unconditional. Every solution of such an equation is a member of a family the
    sample stands for."""
    if not isinstance(found, sp.FiniteSet) or not found or found.has(sp.Piecewise):
        return False
    if residual.is_Mul or not _in_periodic_function(residual, variable):
        return False
    return bool(_factor_members(residual, variable)) and bool(
        _sample(residual, variable)
    )


def _in_periodic_function(expression: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `variable` is in a trigonometric function or an exponent in
    `expression`."""
    return any(
        call.has(variable) for call in expression.atoms(TrigonometricFunction, sp.exp)
    ) or any(
        power.exp.has(variable) for power in expression.atoms(sp.Pow)
    )


def _factor_members(factor: sp.Basic, variable: sp.Symbol) -> list[sp.Basic] | None:
    """The members `_sample` gives for one factor of an equation's numerator, or None.

    The factor is a polynomial in one call `F(u)`, or `a*SIN(u) + b*COS(u) + c` solved
    as one equation in TAN or SIN, as `_kernels` says. The variable's coefficient in
    `u` may be a parameter, by which the members are divided.
    """
    kernels = _kernels(factor, variable)
    if kernels is None:
        return None
    members: list[sp.Basic] = []
    for function, argument, value in kernels:
        slope = sp.diff(argument, variable)
        offset = sp.expand(argument - slope * variable)
        if slope.has(variable) or offset.has(variable) or slope.is_zero is True:
            return None
        for member in _sampled_members(function, value):
            solution = sp.expand_mul((member - offset) / slope)
            if solution not in members:
                members.append(solution)
    return members


def _sine_and_cosine(
    expression: sp.Basic, calls: set[sp.Basic], variable: sp.Symbol
) -> tuple[type, sp.Basic, sp.Basic] | None:
    """`(TAN, u, -b/a)` where `expression` is `a*SIN(u) + b*COS(u)` with `a` nonzero,
    which vanishes exactly where `TAN(u) = -b/a`: where `COS(u)` is zero, `SIN(u)` is
    1 or -1. None otherwise.

    With a term `c` free of the variable, and `a` and `b` nonzero real numbers, it is
    `(SIN, u + p, -c/r)`: with `r = SQRT(a^2 + b^2)` and `p` the angle whose cosine is
    `a/r` and whose sine is `b/r`, `a*SIN(u) + b*COS(u)` is `r*SIN(u + p)`. So Derive
    6.10 solves `SIN(x) + COS(x) = 1` as `SIN(x + pi/4) = SQRT(2)/2`, with the members
    `0`, `pi/2` and `-3*pi/2`."""
    if len(calls) != 2 or {type(call) for call in calls} != {sp.sin, sp.cos}:
        return None
    sine, cosine = sorted(calls, key=lambda call: type(call) is sp.cos)
    if sine.args != cosine.args:
        return None
    s, c = sp.Dummy("s"), sp.Dummy("c")
    written = expression.xreplace({sine: s, cosine: c})
    try:
        polynomial = sp.Poly(written, s, c)
    except sp.PolynomialError:
        return None
    if not set(polynomial.monoms()) <= {(1, 0), (0, 1), (0, 0)}:
        return None
    a, b = polynomial.coeff_monomial(s), polynomial.coeff_monomial(c)
    constant = polynomial.coeff_monomial(1)
    if (a + b + constant).has(variable) or a.is_zero is not False:
        return None
    if constant == 0:
        return (sp.tan, sine.args[0], -b / a)
    if not all(part.is_number and part.is_extended_real for part in (a, b)):
        return None
    across, up = positivity.sign(a), positivity.sign(b)
    if not across or not up:
        return None
    phase = sp.atan(b / a)
    if across < 0:
        phase += up * sp.pi
    radius = sp.sqrt(a**2 + b**2)
    return (sp.sin, sine.args[0] + phase, -constant / radius)


def _sampled_members(function: type, value: sp.Basic) -> list[sp.Basic]:
    """The members of the solutions of `function(u) = value` that Derive 6.10 lists, as
    `_members_from` the principal value: none where TAN is `#i` or `-#i`, at which it has
    no value, or the exponential 0."""
    if function is sp.sin:
        principal = arc_off_the_line(sp.asin(value))
    elif function is sp.cos:
        principal = arc_off_the_line(sp.acos(value))
    elif function is sp.tan:
        principal = arctangent(value)
        if principal.has(sp.oo, sp.zoo, sp.nan):
            return []
    else:
        if value.is_zero:
            return []
        principal = sp.log(value)
    return _members_from(function, principal)


def _members_from(function: type, principal: sp.Basic) -> list[sp.Basic]:
    """The members Derive 6.10 lists of the solutions of an equation `function(u) = c`
    whose principal solution is `a`: the first three distinct values of

    - for SIN, `n*pi + (-1)^n*a` with `n` = 0, 1, -1, 2, -2: `a`, `pi - a`, `-pi - a`,
      and where `pi - a` is `a`, as for `SIN(u) = 1`, `2*pi + a` (`5*pi/2`);
    - for COS, `a`, `-a`, `2*pi - a`, `a - 2*pi`, `-2*pi - a`: `COS(u) = 1` gives 0,
      `2*pi` and `-2*pi`, `COS(u) = -1` gives `pi`, `-pi` and `-3*pi`. Derive writes
      `2*pi - ACOS(c)` as `ASIN(c) + 3*pi/2`;
    - for TAN, `a`, `a + pi`, `a - pi`;
    - for the exponential, `a`, `a + 2*pi*#i`, `a - 2*pi*#i`.

    Two values are the same only where they are proved equal.
    """
    if function is sp.sin:
        candidates = [
            n * sp.pi + sp.S.NegativeOne**n * principal for n in (0, 1, -1, 2, -2)
        ]
    elif function is sp.cos:
        turn = 2 * sp.pi - principal
        if isinstance(principal, sp.acos):
            turn = sp.asin(*principal.args) + 3 * sp.pi / 2
        candidates = [
            principal,
            -principal,
            turn,
            principal - 2 * sp.pi,
            -principal - 2 * sp.pi,
        ]
    elif function is sp.tan:
        candidates = [principal, principal + sp.pi, principal - sp.pi]
    else:
        turn = 2 * sp.pi * sp.I
        candidates = [principal, principal + turn, principal - turn]
    chosen: list[sp.Basic] = []
    for candidate in candidates:
        if any(sp.expand(candidate - other).is_zero for other in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) == _SAMPLED:
            break
    return chosen


def _members_within(
    family: sp.ImageSet, bounds: tuple[sp.Basic, sp.Basic]
) -> list[sp.Basic] | None:
    """The members of one solution family that are real and in `[low, high]`, or None
    if they can't be told exactly or are too many (see `_too_many`).

    A family of a periodic equation is `start + step*n` over the integers `n`, with
    `step` a multiple of the period. Where `step` is real, every member is real or none
    is, and the members in the bounds are those with `n` from the ceiling of `(low -
    start)/step` to the floor of `(high - start)/step`, both proved (see `enclosure`).
    Where it isn't, as for `EXP(x) = 1`, whose members are `2*n*pi*#i`, only the member
    whose imaginary parts cancel can be real.
    """
    (index,) = family.lamda.variables
    member = family.lamda.expr
    step = member.diff(index)
    start = member.subs(index, 0)
    if step.has(index) or step.free_symbols or start.free_symbols:
        return None
    step_real, step_imaginary = _coordinates(step)
    start_real, start_imaginary = _coordinates(start)
    turning = None if step_imaginary is None else positivity.sign(step_imaginary)
    if turning is None:
        return None
    if turning:
        if start_imaginary is None:
            return None
        only = -start_imaginary / step_imaginary
        if not only.is_Rational:
            return None
        return [family.lamda(only)] if only.is_Integer else []
    real = start.is_extended_real
    if real is False:
        return []
    if real:
        start_real = start
    else:
        offset = None if start_imaginary is None else positivity.sign(start_imaginary)
        if offset is None:
            return None
        if offset:
            return []
    if start_real is None:
        return None
    direction = None if step_real is None else positivity.sign(step_real)
    low, high = bounds
    if not direction or not (low.is_finite and high.is_finite):
        return None
    first, last = (low - start_real) / step_real, (high - start_real) / step_real
    if direction < 0:
        first, last = last, first
    lowest, highest = proved_ceiling(first), proved_floor(last)
    if not (isinstance(lowest, sp.Integer) and isinstance(highest, sp.Integer)):
        return None
    if _too_many(int(highest - lowest) + 1):
        return None
    return [family.lamda(n) for n in range(int(lowest), int(highest) + 1)]


def _coordinates(value: sp.Basic) -> tuple[sp.Basic | None, sp.Basic | None]:
    """The real and the imaginary part of the number `value`, each None where it is
    left as `re` or `im` of something."""
    parts = value.as_real_imag()
    return tuple(None if part.has(sp.re, sp.im) else part for part in parts)


def _distance(value: sp.Basic) -> tuple[int, float, int]:
    """The distance of a family member from the origin, with ties going to the positive
    one."""
    number = _complex(value)
    if number is None:
        return (1, 0.0, 0)
    return (0, abs(number), 0 if number.real >= 0 else 1)


def _is_everything(found: sp.Set) -> bool:
    """Whether the set contains every value, i.e. the equation is an identity."""
    return found in (sp.S.Complexes, sp.S.Reals, sp.S.UniversalSet)


def _residual_form(
    value: sp.Basic, context: Context, unknowns: Sequence[sp.Symbol] | None = None
) -> sp.Basic:
    """Construct an equation still subject to complex search.

    Principal logs must retain phase. The declaration that makes x real
    on the worksheet does not license LN(x²) = 2*LN(ABS(x)) here. An
    unsolved relation can have several unknowns. Keep their names and
    ordering while calculating with complex variables.
    """
    if not value.has(sp.log):
        return scalar_form(value, context)
    if unknowns is None:
        unknowns = [x for x in value.free_symbols if type(x) is sp.Symbol]
    names = {x: sp.Symbol(x.name, complex=True) for x in unknowns}
    result = scalar_form(value.xreplace(names), context)
    return result.xreplace({y: x for x, y in names.items()})


def _unsolved(expression: sp.Basic, context: Context) -> tuple[sp.Basic, ...]:
    """The relation, the answer for anything unsolved.

    An equation is written as `_rearranged` says: `SIN(x) = 1 - x/6` comes back as
    `6*SIN(x) + x = 6`. Another relation keeps its operator, with its residual on the
    left: `x^2 < y` is `x^2 - y < 0`. A relation whose sides can't be subtracted is
    returned as is.
    """
    func = expression.func if isinstance(expression, Relational) else sp.Eq
    try:
        if func is sp.Eq:
            return (_rearranged(_residual(expression), context),)
        residual = _residual_form(_residual(expression), context)
    except Exception:
        return (expression,)
    return (_relation(func, residual, sp.Integer(0)),)


def unsolved_equation(residual: sp.Basic, context: Context) -> sp.Basic:
    """`residual = 0` written as an unsolved equation (see `_rearranged`)."""
    try:
        return _rearranged(residual, context)
    except Exception:
        return _relation(sp.Eq, residual, sp.Integer(0))


def _rearranged(residual: sp.Basic, context: Context) -> sp.Basic:
    """`residual = 0` as an unsolved equation is written: the numerator of its common
    fraction, with integer coefficients that share no factor and its leading term
    positive, with the number term moved to the right side.

    So `x^5 + x + 3` is `x^5 + x = -3`, `1.5*x*COS(x) - SIN(x)/2` is `3*x*COS(x) -
    SIN(x) = 0`, and terms in parameters stay on the left: `v - 2*u - 1` is `v - 2*u =
    1`. The denominator's zeros are no solutions, so leaving it out loses nothing.
    """
    numerator = sp.fraction(sp.together(residual))[0]
    numerator = _residual_form(numerator, context)
    _, primitive = numerator.as_content_primitive()
    if _leads_negative(primitive, context):
        primitive = -primitive
    number = sp.Add(*(term for term in sp.Add.make_args(primitive) if term.is_number))
    left = primitive - number
    if left == 0:
        return _relation(sp.Eq, primitive, sp.Integer(0))
    # Moving the constant can expose a common bracket or exponential
    # column. Use the same sum constructor as a worksheet expression.
    if isinstance(left, sp.Expr) and left.is_commutative:
        left = factored.layout(factored.read(left, make=factored.grouped))
    return _relation(sp.Eq, left, -number)


def _leads_negative(expression: sp.Basic, context: Context) -> bool:
    """Whether the term of `expression` written first has a negative coefficient."""
    try:
        terms = term_order(expression.as_ordered_terms(), context.order)
    except Exception:
        return expression.could_extract_minus_sign()
    return terms[0].could_extract_minus_sign()


def _unsolvable(expression: sp.Basic, context: Context) -> tuple[sp.Basic, ...]:
    """The residual form of anything, for code paths that give up. A system gives its
    vector of residuals, since "no solutions found" would be false.
    """
    equations = equations_of(expression)
    if equations is None:
        return _unsolved(expression, context)
    residuals = [_unsolved(equation, context)[0] for equation in equations]
    return (Vector(*residuals),)


# -- inequalities ------------------------------------------------------------


def _inequality(
    relation: Relational,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """`<`, `<=`, `>`, `>=` and `/=`, solved into ranges of the variable.

    A one-variable problem is solved as a set, giving one chained entry per interval.
    Anything else, such as a symbolic bound, goes to `reduce_inequalities`. A periodic
    one is solved `within` bounds over each period they meet (`_periods_within`).
    Without bounds it is left as it is, as Derive 6.10 leaves `SIN(x) > 0` and `COS(x)
    > 1/2`: its solutions are ranges in every period, which no finite answer lists, and
    those of one period are not the solution set. Where it holds for no value or for every
    value, it is solved all the same: `SIN(x) > 2` is false and `SIN(x) <= 1` true, as in
    Derive.
    """
    if isinstance(relation, sp.Unequality):
        return _unequal(relation, variable, context, constants)
    # Relations arrive unevaluated, as Simplify builds them; the solvers need the
    # evaluated form.
    evaluated = _evaluated(relation)
    if evaluated is sp.true:
        return (_equated(variable, constants.fresh(), context),)
    if evaluated is sp.false:
        return ()
    if evaluated.free_symbols == {variable}:
        ordered = evaluated.reversed if evaluated.rhs.has(variable) else evaluated
        found = inverted(ordered, variable, context.branch)
        if found is None:
            try:
                found = sp.solve_univariate_inequality(
                    evaluated, variable, relational=False
                )
            except Exception:
                found = None
        region = _WITHIN.get()
        if region is None and _period(evaluated, variable) is not None:
            if found is sp.S.EmptySet:
                return ()
            if found is not None and _is_everything(found):
                return (_equated(variable, constants.fresh(), context),)
            return (relation,)
        if found is not None and region is not None:
            found = _periods_within(found, evaluated, variable, region.bounds)
            if found is None:
                region.periodic = True
                return _unsolved(relation, context)
        if found is not None:
            entries = _ranges(found, variable, context, constants)
            if entries is not None:
                return entries
    try:
        reduced = sp.reduce_inequalities([evaluated], [variable])
    except Exception:
        return _unsolved(relation, context)
    entries = _reduced(reduced, variable, context, constants)
    if entries is None:
        return _unsolved(relation, context)
    return entries


def _periods_within(
    found: sp.Set,
    relation: Relational,
    variable: sp.Symbol,
    bounds: tuple[sp.Basic, sp.Basic],
) -> sp.Set | None:
    """The solutions of `relation` in every period that `[low, high]` meets, from
    `found`, sympy's solutions of it; `found` itself where `relation` isn't periodic,
    and None where the periods can't be placed exactly, or they or the ranges in them
    are more than `_MOST_RANGES`.

    Sympy solves a periodic inequality over the one period `[0, period)` and returns
    the solutions there, which are those of every other period shifted: `SIN(x) > 0`
    is `0 < x < pi` there, and between 0 and 10 also `2*pi < x < 3*pi`.
    """
    if found is sp.S.EmptySet or _is_everything(found):
        return found
    try:
        period = sp.periodicity(relation.lhs - relation.rhs, variable)
        if period is None or period == 0:
            return found
        region = _WITHIN.get()
        if region is not None:
            region.periodic = True
        if found.is_subset(sp.Interval.Ropen(0, period)) is not True:
            return None
    except Exception:
        return None
    low, high = bounds
    if positivity.sign(period) != 1 or not (low.is_finite and high.is_finite):
        return None
    first, last = proved_floor(low / period), proved_floor(high / period)
    if not (isinstance(first, sp.Integer) and isinstance(last, sp.Integer)):
        return None
    # Every period holds a copy of `found`, its ranges or its values.
    ranged = any(not piece.is_FiniteSet for piece in _pieces(found))
    if _too_many(int(last - first) + 1, _MOST_RANGES if ranged else _MOST_LISTED):
        return None
    shifted = [
        _shifted(found, n * period) for n in range(int(first), int(last) + 1)
    ]
    if any(piece is None for piece in shifted):
        return None
    joined = _swept_union(shifted)
    points = [piece for piece in _pieces(joined) if piece.is_FiniteSet]
    if _too_many(len(_pieces(joined)) - len(points), _MOST_RANGES) or _too_many(
        sum(len(piece.args) for piece in points)
    ):
        return None
    return joined


def _pieces(found: sp.Set) -> tuple[sp.Set, ...]:
    """The intervals and finite sets whose union is `found`."""
    return found.args if isinstance(found, sp.Union) else (found,)


@cacheit
def _period(relation: Relational, variable: sp.Symbol) -> sp.Basic | None:
    """The positive real period of `relation` in `variable`, or None if it has none that
    sympy finds and proves positive."""
    try:
        period = sp.periodicity(relation.lhs - relation.rhs, variable)
    except Exception:
        return None
    if period is None or positivity.sign(period) != 1:
        return None
    return period


def _shifted(found: sp.Set, amount: sp.Basic) -> sp.Set | None:
    """`found`, a union of intervals and points, moved by `amount`, or None for a set
    of any other kind."""
    if isinstance(found, sp.Interval):
        return sp.Interval(
            found.start + amount, found.end + amount, found.left_open, found.right_open
        )
    if isinstance(found, sp.FiniteSet):
        return sp.FiniteSet(*(value + amount for value in found.args))
    if isinstance(found, sp.Union):
        pieces = [_shifted(piece, amount) for piece in found.args]
        if any(piece is None for piece in pieces):
            return None
        return sp.Union(*pieces)
    return None


def _unequal(
    relation: Relational,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """`u /= v`, solved as every real value but the real solutions of `u = v`:
    `x^2 /= 4` is `x /= -2 AND x /= 2`. An equation without solutions makes it hold
    everywhere, an identity nowhere, and an unsolved one leaves it unsolved. So does a
    periodic one without bounds, whose solutions are families, which no conjunction of
    inequations excludes: `SIN(x) /= 0` is not `x /= 0 AND x /= pi`.

    Derive 6.10 gives `x /= -pi AND x /= pi AND x /= 0` for `SOLVE(SIN(x) /= 0, x)`,
    the equation's three members excluded. Rederive leaves `SIN(x) /= 0` as it is:
    Derive's answer holds at `x = 2*pi`, where `SIN(x) /= 0` doesn't.
    """
    if _WITHIN.get() is None and _period(relation, variable) is not None:
        return (relation,)
    found = _equation(
        _residual(relation), variable, context, None, (), constants, True
    )
    values = []
    for entry in found:
        if _is_identity(entry, variable, constants):
            return ()
        if not (
            isinstance(entry, sp.Equality)
            and entry.lhs == variable
            and not entry.rhs.has(variable, sp.Piecewise)
        ):
            return _unsolved(relation, context)
        values.append(entry.rhs)
    region = _WITHIN.get()
    if region is not None:
        # Within bounds only the values in them are excluded, as the ranges between
        # them are those cut to the bounds.
        values = [value for value in values if not _outside(value, region.bounds)]
        if _too_many(len(values), _MOST_RANGES):
            return _unsolved(relation, context)
    if not values:
        return (_equated(variable, constants.fresh(), context),)
    return (sp.And(*(_relation(sp.Ne, variable, value) for value in values)),)


def _evaluated(relation: Relational) -> sp.Basic:
    try:
        return relation.func(relation.lhs, relation.rhs)
    except Exception:
        return relation


def _ranges(
    found: sp.Set,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...] | None:
    """One entry per piece of a solution set, or None if it isn't a range."""
    if found is sp.S.EmptySet:
        return ()
    if _is_everything(found):
        return (_equated(variable, constants.fresh(), context),)
    if isinstance(found, sp.Union):
        gathered: list[sp.Basic] = []
        for piece in found.args:
            part = _ranges(piece, variable, context, constants)
            if part is None:
                return None
            gathered.extend(part)
        return tuple(gathered)
    if isinstance(found, sp.FiniteSet):
        return _answers(variable, found.args, context)
    if isinstance(found, sp.Interval):
        return (_span(found, variable, context, constants),)
    return None


def _span(
    interval: sp.Interval,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> sp.Basic:
    """One interval as a relation: a chain for two finite ends, a single relation for one,
    and an identity for none.
    """
    if interval == sp.S.Reals:
        return _equated(variable, constants.fresh(), context)
    return interval_relation(interval, variable, context)


def interval_relation(
    interval: sp.Interval, variable: sp.Symbol, context: Context, *, evaluate: bool = False
) -> sp.Basic:
    """Construct the endpoints of an answer in the same algebra as a point.

    Simplify can discharge a bound from the variable's assumptions. Solve
    must keep each bound it derived, even when the variable is declared.
    """
    parts = []
    for endpoint, closed, opened, strict in (
        (interval.start, sp.Ge, sp.Gt, interval.left_open),
        (interval.end, sp.Le, sp.Lt, interval.right_open),
    ):
        if endpoint.is_infinite:
            continue
        value = scalar_form(endpoint, context)
        relation = opened if strict else closed
        parts.append(relation(variable, value, evaluate=evaluate))
    return sp.And(*parts)


def confined(
    entry: sp.Basic | None,
    variable: sp.Symbol,
    bounds: tuple[sp.Basic, sp.Basic],
    context: Context,
    constants: _Constants | None = None,
) -> tuple[sp.Basic, ...] | None:
    """The entries of a range or value of `variable` cut to `[low, high]`, None for
    `entry` standing for every value: `x > 2` in `[0, 5]` is `2 < x <= 5`, and every
    value in `[1, 3]` is `1 <= x <= 3`. A value or a range that ends at a parameter, or
    an end that can't be compared with a bound exactly, gives None. Every value between
    infinite bounds is `x = @k`, from `constants`."""
    low, high = bounds
    try:
        found = sp.Interval(low, high)
        if entry is not None:
            region = _region(entry, variable)
            if region is None:
                return None
            found = _intersection([[region], [found]])
    except Exception:
        return None
    if found.has(sp.Min, sp.Max):
        return None
    constants = constants or _Constants(context.arbitrary_index)
    entries = _ranges(found, variable, context, constants)
    if entries is None:
        return None
    # A range between two ends is written from its lower end, beside other relations
    # too: `2 < x AND x <= 5 AND a = b`.
    return tuple(
        InOrder(*sorted(entry.args, key=lambda relation: relation.lhs == variable))
        if isinstance(entry, sp.And)
        else entry
        for entry in entries
    )


def between(value: sp.Basic, bounds: tuple[sp.Basic, sp.Basic]) -> list[sp.Basic]:
    """The relations that put `value` in `[low, high]`, `low <= value` and `value <=
    high`, without one at an infinite bound."""
    low, high = bounds
    return [
        relation
        for relation in (
            sp.Le(low, value, evaluate=False),
            sp.Le(value, high, evaluate=False),
        )
        if not relation.has(sp.oo, -sp.oo)
    ]


def _bounded_ranges(
    entries: tuple[sp.Basic, ...],
    variable: sp.Symbol,
    bounds: tuple[sp.Basic, sp.Basic],
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """The entries solving an inequality cut to the bounds. A range that can't be cut
    exactly holds where it is inside them; a relation left unsolved stays as it is."""
    bounded: list[sp.Basic] = []
    for entry in entries:
        if _is_identity(entry, variable, constants):
            cut = (
                (entry,)
                if bounds == (-sp.oo, sp.oo)
                else _everything_within(variable, bounds, context, constants)
            )
        elif solved_range(entry, variable):
            cut = confined(entry, variable, bounds, context, constants)
            if cut is None:
                cut = (InOrder(*conjuncts_of(entry), *between(variable, bounds)),)
        else:
            cut = (entry,)
        bounded.extend(part for part in cut or () if part not in bounded)
    return tuple(bounded)


def _everything_within(
    variable: sp.Symbol,
    bounds: tuple[sp.Basic, sp.Basic],
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """Every value of `variable` in `[low, high]`, as the range of the bounds: `1 <= x
    <= 3`."""
    cut = confined(None, variable, bounds, context, constants)
    return (InOrder(*between(variable, bounds)),) if cut is None else cut


def solved_range(entry: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `entry` is a value or a range of `variable` as solving writes one: each
    relation has the variable alone on one side, `x > a`, `-2 < x < 2`, `x /= 2`."""
    return all(
        isinstance(relation, Relational)
        and (
            relation.lhs == variable
            and not relation.rhs.has(variable)
            or relation.rhs == variable
            and not relation.lhs.has(variable)
        )
        for relation in conjuncts_of(entry)
    )


def _region(entry: sp.Basic, variable: sp.Symbol) -> sp.Set | None:
    """The real values of `variable` a value or a range of it with number ends holds
    at, or None."""
    region: sp.Set = sp.S.Reals
    excluded: list[sp.Basic] = []
    for relation in conjuncts_of(entry):
        if not isinstance(relation, Relational):
            return None
        if relation.rhs == variable:
            relation = relation.reversed
        end = relation.rhs
        if relation.lhs != variable or end.free_symbols or not end.is_extended_real:
            return None
        if isinstance(relation, sp.Equality):
            part: sp.Set = sp.FiniteSet(end)
        elif isinstance(relation, sp.Unequality):
            excluded.append(end)
            continue
        elif isinstance(relation, sp.StrictLessThan):
            part = sp.Interval.open(-sp.oo, end)
        elif isinstance(relation, sp.LessThan):
            part = sp.Interval(-sp.oo, end)
        elif isinstance(relation, sp.StrictGreaterThan):
            part = sp.Interval.open(end, sp.oo)
        elif isinstance(relation, sp.GreaterThan):
            part = sp.Interval(end, sp.oo)
        else:
            return None
        region = region.intersect(part)
    if not excluded:
        return region
    return _excluding(region, excluded)


def _excluding(region: sp.Set, points: list[sp.Basic]) -> sp.Set:
    """`region` without the real numbers `points`. The points are put in order (see
    `_spans`), so that the values of a periodic inequation in many periods are left out
    in a sort and one sweep."""
    ordered, pieces = _spans([sp.FiniteSet(*points)]), _spans([region])
    if ordered is not None and pieces is not None:
        ends = [sp.S.NegativeInfinity, *(point.low for point in ordered), sp.S.Infinity]
        gaps = [_Span(low, high, True, True) for low, high in itertools.pairwise(ends)]
        common = _common(pieces, gaps)
        if common is not None:
            return _set_of(common)
    for point in points:
        region = region.intersect(
            sp.Union(sp.Interval.open(-sp.oo, point), sp.Interval.open(point, sp.oo))
        )
    return region


def _reduced(
    reduced: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...] | None:
    """The answer of `reduce_inequalities`, as entries with the variable on the left."""
    if reduced is sp.true:
        return (_equated(variable, constants.fresh(), context),)
    if reduced is sp.false:
        return ()
    if isinstance(reduced, sp.Or):
        gathered: list[sp.Basic] = []
        for part in reduced.args:
            entries = _reduced(part, variable, context, constants)
            if entries is None:
                return None
            gathered.extend(entries)
        return tuple(gathered)
    if isinstance(reduced, sp.And):
        # Symbolic endpoints need not be comparable. A list of excluded
        # points is more concise than the intervals between them.
        if reduced.free_symbols != {variable} or all(
            isinstance(part, sp.Unequality) for part in reduced.args
        ):
            if not all(isinstance(part, Relational) for part in reduced.args):
                return None
            parts = [oriented(_written(part, context)) for part in reduced.args]
            return (sp.And(*parts),)
        # Individual ranges may overlap, contradict one another or
        # split into several pieces at a pole. For example, two bounds
        # on -30/k give (k < 0 OR k >= 9) AND k > 0 AND k <= 30.
        # Intersect the unions directly, without distributing the AND.
        regions = []
        for clause in reduced.args:
            pieces = []
            for entry in disjuncts_of(clause):
                piece = _region(entry, variable)
                if piece is None:
                    return None
                pieces.append(piece)
            regions.append(pieces)
        return _common_ranges(regions, variable, context, constants)
    if isinstance(reduced, Relational):
        return (oriented(_written(reduced, context)),)
    return None


def _written(relation: Relational, context: Context) -> Relational:
    """A relation with both sides in normal form, so `x >= 3*y/2 - 7/2` becomes `x >= (3*y
    - 7)/2`.
    """
    return _relation(
        relation.func,
        scalar_form(relation.lhs, context),
        scalar_form(relation.rhs, context),
    )


# -- systems -----------------------------------------------------------------


def _system(
    equations: tuple[Relational, ...],
    context: Context,
    variables: tuple[str, ...],
    constants: _Constants,
    real: bool,
    bounds: tuple[sp.Basic, sp.Basic] | None = None,
) -> tuple[sp.Basic, ...]:
    """A vector of equations, solved for as many variables as there are equations.

    Each solution is one entry, the solution vector. Unchosen variables stay on the
    right, so `[x + y + z = 1, x - y = 0]` can be solved for `x` and `y`. With `real`,
    a solution with any known non-real value is dropped. Solutions that can't be written
    follow as the vector of their reduced equations, one per factor of the eliminating
    polynomial without radical roots, as a single equation keeps such a factor (see
    `_split`).

    A relation in none of the variables is a condition on the parameters, which each
    solution of the others carries. `bounds` confine the search for a single equation
    left beside such conditions, as they do for an equation on its own.
    """
    joined = Vector(*equations)
    chosen = _chosen(joined, context, variables, len(equations))
    if not chosen:
        return _unsolvable(joined, context)
    names = tuple(variable.name for variable in chosen)
    if bounds is not None and len(equations) == 1:
        return _scalar(equations[0], context, names, bounds, (), constants, real)
    region = _WITHIN.get()
    if (
        len(chosen) == 1
        and len(equations) > 1
        and all(equation.has(*chosen) for equation in equations)
    ):
        # Without bounds given, a periodic conjunction is bounded by its own
        # inequalities: `SIN(x) = 1/2 AND -3 < x <= 10` as between -3 and 10.
        interval = (
            region.bounds
            if region is not None
            else _bounds_read(equations, chosen[0])
            if any(periodic(equation, chosen[0]) for equation in equations)
            else None
        )
        if interval is not None:
            found = _conjunction_within(
                equations, chosen[0], context, constants, real, interval
            )
            if found is not None:
                return found
    if not all(isinstance(equation, sp.Equality) for equation in equations):
        sides = [relation for relation in equations if not relation.has(*chosen)]
        # The inequalities are taken apart first, so that equations left in the
        # parameters are conditions as in a system of equations.
        split = [
            relation for relation in sides if not isinstance(relation, sp.Equality)
        ] or sides
        if not split or len(split) == len(equations):
            return _inequalities(equations, chosen, context, constants)
        conditions = []
        for relation in split:
            truth = _side_truth(relation)
            if truth is False:
                return ()
            if truth is None:
                conditions.append(relation)
        rest = tuple(relation for relation in equations if relation not in split)
        found = _system(rest, context, names, constants, real, bounds)
        return tuple(Vector(*_conjuncts(entry), *conditions) for entry in found)
    residuals = [_residual(equation) for equation in equations]
    conditions: list[sp.Basic] = []
    if any(residual.has(*chosen) for residual in residuals):
        # An equation in none of the variables is a condition on the parameters that
        # every solution carries, written as given: `[2*y*COS(t) = 3*SIN(2*t), SIN(2*t)
        # = 0]` solved for `y` is `y = 3*SIN(t)/COS(t) AND SIN(2*t) = 0`. One that is
        # false has none.
        #
        # Derive 6.10 gives `[]` for `SOLVE([x + y = 1, a = 0], [x, y])`. Rederive gives
        # `[x + y = 1 AND a = 0]`: `[]` is wrong when `a = 0`, where every point of the
        # line `x + y = 1` is a solution. This departure is the maintainer's decision,
        # made after reviewing Derive's answer; don't change it to follow Derive without
        # asking.
        kept = []
        rearranged: list[sp.Basic] = []
        for equation, residual in zip(equations, residuals, strict=True):
            if residual.has(*chosen):
                kept.append(residual)
                continue
            zero = _vanishes_identically(residual)
            if zero is False:
                return ()
            if zero is not True and not _cancels(residual, chosen[0]):
                conditions.append(equation)
                rearranged.append(unsolved_equation(residual, context))
        if conditions and _inconsistent(
            [condition.lhs - condition.rhs for condition in rearranged], ()
        ):
            return ()
        if conditions:
            # A condition that gives a parameter its value holds in every solution, so
            # the value replaces the parameter in the other equations.
            fixed = {
                condition.lhs: condition.rhs
                for condition in rearranged
                if isinstance(condition, sp.Equality)
                and isinstance(condition.lhs, sp.Symbol)
                and not condition.rhs.has(condition.lhs, *chosen)
            }
            substituted = [residual.xreplace(fixed) for residual in kept]
            if all(residual.has(*chosen) for residual in substituted):
                kept = substituted
            found = _system(
                tuple(_relation(sp.Eq, residual, 0) for residual in kept),
                context,
                names,
                constants,
                real,
                bounds,
            )
            return tuple(
                Vector(*_conjuncts(entry), *dict.fromkeys(conditions)) for entry in found
            )
        residuals = kept
    solved = _linear(residuals, chosen, constants)
    if solved == []:
        # Inconsistent only where the parameters take no special values: `[a = x, a =
        # y]` holds where `x = y`, and `[a = COS(t)^2 + 1, a = 2 - SIN(t)^2]` everywhere.
        # The equations that depend on the others are conditions on the parameters.
        #
        # Derive 6.10 gives `false` for `SOLVE(x + y = 1 AND 2*x + 2*y = k, [x, y])` and
        # `[]` for its SOLUTIONS, and leaves `SOLVE(x = a AND x = b, x)` unsolved with
        # `[]` for its SOLUTIONS. Rederive gives `x + y = 1 AND k = 2` and `[[IF(k = 2,
        # @1), IF(k = 2, 1 - @1)]]`, and `x = a AND a - b = 0` and `[IF(a - b = 0, a)]`.
        # At `k = 2` every point of the line `x + y = 1` is a solution, and at `a = b` so
        # is `x = a`, so `false` and `[]` are wrong there, and the second system is solved
        # where Derive gives no answer. This departure is the maintainer's decision, made
        # after reviewing Derive's answer; don't change it to follow Derive without
        # asking.
        dependent = _dependent_conditions(residuals, chosen)
        if dependent is None:
            return _unsolvable(joined, context)
        independent, left = dependent
        if not any(residual.has(*chosen) for residual in independent):
            # No equation is in the variables: the system is its conditions alone.
            if any(
                _vanishes_identically(residual) is False for residual in left
            ) or _inconsistent(left, ()):
                return ()
            return _unsolvable(joined, context)
        if not left:
            return _unsolvable(joined, context)
        return _system(
            (
                *(_relation(sp.Eq, residual, 0) for residual in independent),
                *(unsolved_equation(residual, context) for residual in left),
            ),
            context,
            names,
            constants,
            real,
            bounds,
        )
    remaining: list[_Unwritten] = []
    if solved is None:
        solved = _one_at_a_time(residuals, chosen, context, constants, real)
    if solved is None:
        split = _nonlinear(
            residuals, chosen, numeric=context.precision is not Precision.EXACT
        )
        if split is None:
            if _inconsistent(residuals, chosen):
                return ()
            return _unsolvable(joined, context)
        solved, remaining = split
    if remaining and context.precision is not Precision.EXACT:
        completed = [
            _numerically(part, residuals, chosen, context, real) for part in remaining
        ]
        if all(part is not None for part in completed):
            solved = solved + [mapping for part in completed for mapping in part]
            remaining = []
    if real:
        solved = [
            mapping
            for mapping in solved
            if not any(_imaginary(value) for value in mapping.values())
        ]
    solved = [_with_arbitrary_values(mapping, chosen, constants) for mapping in solved]
    answers = [
        Vector(
            *(
                _equated(variable, mapping.get(variable, variable), context)
                for variable in chosen
            )
        )
        for mapping in solved
    ]
    for part in remaining:
        answers.append(
            Vector(
                *(
                    unsolved_equation(value, context)
                    if variable is None
                    else _equated(variable, value, context)
                    for variable, value in part
                )
            )
        )
    return tuple(answers)


def _one_at_a_time(
    residuals: list[sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    context: Context,
    constants: _Constants,
    real: bool,
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solutions of a system with an equation in one variable that has families of
    solutions, found by solving an equation in one variable at a time, as a single
    equation is solved, and the others at each of its solutions; None where the system
    has no such equation, or isn't solved this way to the end.

    So each family is written as a single equation writes it (see
    `_families_written`): `[TAN(x) = 1, y = x]` is solved for `x` and `y` with `x =
    pi/4 + n*pi` and `y` the same, and `[#e^x = 2, y = x]` with `x = LN(2) +
    2*n*pi*#i`. Each variable with families has an arbitrary integer of its own: Derive
    6.10 leaves `[SIN(x) = 0, COS(y) = 1]` unsolved, and here it is `x = pi*@n1` and `y
    = 2*pi*@n2`. That is a correct answer where Derive gives none, as for the other
    systems Derive leaves unsolved that Rederive solves.
    """
    periodic = [
        variable
        for variable in chosen
        if any(_in_periodic_function(residual, variable) for residual in residuals)
    ]
    if _WITHIN.get() is not None or not periodic:
        return None
    for variable in periodic:
        # The arbitrary integers in the order of the variables, whichever is solved
        # for first.
        _integer_of(variable)
    angles = [
        variable
        for variable in chosen
        if any(
            call.has(variable)
            for residual in residuals
            for call in residual.atoms(TrigonometricFunction)
        )
    ]
    if len(angles) == 1:
        # A system in the cosine and sine of one angle gives the family of each of its
        # solutions on the unit circle (see `_on_circles`).
        circled = _on_circles(residuals, chosen, context.precision is not Precision.EXACT)
        if circled is not None:
            return circled[0]
    return _triangular(residuals, chosen, context, constants, real)


def _triangular(
    residuals: list[sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    context: Context,
    constants: _Constants,
    real: bool,
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """`_one_at_a_time` without its checks: the equations solved one at a time, the first
    in one variable alone first. An equation in a periodic function of its variable is
    solved this way only where it has no parameters but the arbitrary integers of the
    solutions put into it, and is of a form whose families are known (see
    `_kernel_families`), or where Lambert W solves it on every branch, with parameters
    or without (see `_lambert`)."""
    if not residuals:
        return None if chosen else [{}]
    for index, residual in enumerate(residuals):
        own = [variable for variable in chosen if residual.has(variable)]
        if len(own) != 1:
            continue
        (variable,) = own
        parameters = {
            symbol for symbol in residual.free_symbols if not _is_integer_index(symbol)
        }
        if (
            _in_periodic_function(residual, variable)
            and _lambert_form(residual, variable, ()) is None
            and (parameters != {variable} or _kernel_families(residual, variable) is None)
        ):
            # Its families of solutions aren't known, or it has parameters, and the
            # general solver gives Derive's solutions: the two of the
            # Reuleaux triangle's `[x = a - a*COS(t) - SQRT(3)*a*SIN(t), y = ...]` (DUG
            # Newsletter 108), where Simplify writes the first equation in `SIN(t +
            # pi/6)`, which solved for `t` has two families.
            return None
        values = []
        for entry in _equation(residual, variable, context, None, (), constants, real):
            if not (
                isinstance(entry, sp.Equality)
                and entry.lhs == variable
                and not entry.rhs.has(*chosen, *constants.minted, sp.Piecewise)
            ):
                return None
            values.append(entry.rhs)
        rest = residuals[:index] + residuals[index + 1 :]
        others = tuple(other for other in chosen if other != variable)
        solutions: list[dict[sp.Symbol, sp.Basic]] = []
        for value in values:
            substituted = []
            for part in rest:
                part = part.xreplace({variable: value})
                if part.has(*others):
                    substituted.append(part)
                    continue
                zero = _vanishes_identically(part)
                if zero is None:
                    return None
                if not zero:
                    break
            else:
                found = _triangular(substituted, others, context, constants, real)
                if found is None:
                    return None
                solutions.extend({variable: value, **mapping} for mapping in found)
        return solutions
    return None


def periodic(expression: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `expression` has a function of `variable` that repeats: a trigonometric
    function, or a power whose exponent in it may be non-real, as `#e^(#i*x)`. Sympy
    solves a relation in one with the solutions of one period, or near the origin."""
    if any(call.has(variable) for call in expression.atoms(TrigonometricFunction)):
        return True
    return any(
        power.exp.has(variable) and power.exp.is_extended_real is not True
        for power in expression.atoms(sp.Pow, sp.exp)
    )


def _conjunction_within(
    relations: tuple[Relational, ...],
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
    real: bool,
    bounds: tuple[sp.Basic, sp.Basic],
) -> tuple[sp.Basic, ...] | None:
    """Relations in one variable that must all hold, one of them with a family of
    solutions or a periodic inequality, solved `within` `bounds`, those given to the
    solve or read from the inequalities among them (see `_bounds_read`); None for
    relations with neither, which are solved as a system.

    Solved as a system, such a relation would give its solutions near the origin
    only. Here each relation is solved on its own, exactly, and what they solve to in
    the bounds is intersected. With an equation among them that solves to a list of
    values, the solutions are those of its values at which every other relation is
    proved to hold: `SIN(x) = 0 AND COS(x) = 1` between 0 and 20 is `0`, `2*pi`, `4*pi`
    and `6*pi`. A relation that holds at a value only for some values of the parameters
    is the condition the value is a solution under: `SIN(x) = 0 AND x > a` between 0
    and 1 is `x = 0` where `a < 0`. Without such an equation the ranges of the
    inequalities are intersected. Where the intersection can't be found exactly, the
    relations are left unsolved.
    """
    exact = context.with_precision(Precision.EXACT)
    # An identity among the relations mints a constant that no answer shows.
    scratch = _Constants(constants.next)
    # A relation left unsolved for too many solutions leaves the conjunction unsolved
    # only where the values of another don't solve it.
    with within(bounds) as region, crowding() as record:
        solved = [
            _scalar(relation, exact, (variable.name,), None, (), scratch, real)
            for relation in relations
        ]
    if not region.periodic:
        return None
    found = _intersected(
        relations, solved, variable, context, constants, scratch, bounds
    )
    if found is not None:
        return found
    if record.crowded:
        _crowded()
    return _unsolvable(Vector(*relations), context)


def _bounds_read(
    relations: tuple[Relational, ...], variable: sp.Symbol
) -> tuple[sp.Basic, sp.Basic] | None:
    """The closed interval that the inequalities among `relations` linear in `variable`
    with number ends confine it to, as the bounds of `SOLVE(u, x, a, b)`: `-3 < x AND x
    <= 10` gives -3 and 10. None where they don't bound it on both sides, or where two
    ends on one side can't be compared exactly. Whether an end is itself a solution is
    left to the inequality, which `_conjunction_within` solves with the others."""
    ends: dict[bool, sp.Basic] = {}
    for relation in relations:
        if not isinstance(
            relation,
            (sp.StrictLessThan, sp.LessThan, sp.StrictGreaterThan, sp.GreaterThan),
        ):
            continue
        difference = relation.lhs - relation.rhs
        if difference.free_symbols != {variable}:
            continue
        polynomial = difference.as_poly(variable)
        if polynomial is None or polynomial.degree() != 1:
            continue
        slope, offset = polynomial.all_coeffs()
        sign = proved_sign(slope)
        end = -offset / slope
        if sign is None or end.is_extended_real is not True or not end.is_finite:
            continue
        # `slope*x + offset < 0` with a positive slope bounds `x` from above.
        upper = isinstance(relation, (sp.StrictLessThan, sp.LessThan)) == (sign > 0)
        if upper not in ends:
            ends[upper] = end
            continue
        nearer = proved_sign(end - ends[upper])
        if nearer is None:
            if not _number_zero(end - ends[upper]):
                return None
        elif (nearer < 0) == upper:
            ends[upper] = end
    if len(ends) < 2:
        return None
    return ends[False], ends[True]


def _intersected(
    relations: tuple[Relational, ...],
    solved: list[tuple[sp.Basic, ...]],
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
    scratch: _Constants,
    bounds: tuple[sp.Basic, sp.Basic],
) -> tuple[sp.Basic, ...] | None:
    """The entries that hold where every one of `relations` does, from `solved`, what
    each of them solves to on its own, with the identities among them minted from
    `scratch`; None where that can't be told exactly (see `_conjunction_within`).

    The values are taken from an equation whose values are free of the parameters
    where there is one, so that the conditions on them are the parameters' values."""
    listed = [
        (relation, [entry.rhs for entry in entries])
        for relation, entries in zip(relations, solved, strict=True)
        if isinstance(relation, sp.Equality)
        and all(
            isinstance(entry, sp.Equality)
            and entry.lhs == variable
            and not entry.rhs.has(variable, sp.Piecewise)
            and not _is_identity(entry, variable, scratch)
            for entry in entries
        )
    ]
    if listed:
        relation, values = min(
            listed, key=lambda pair: any(value.free_symbols for value in pair[1])
        )
        return _values_holding(relations, relation, values, variable, context, bounds)
    regions: list[list[sp.Set]] = []
    for relation, entries in zip(relations, solved, strict=True):
        pieces = []
        for entry in entries:
            if _is_identity(entry, variable, scratch):
                piece: sp.Set | None = sp.S.Reals
            elif isinstance(relation, sp.Equality) or not solved_range(entry, variable):
                return None
            else:
                piece = _region(entry, variable)
            if piece is None:
                return None
            pieces.append(piece)
        regions.append(pieces)
    return _common_ranges(regions, variable, context, constants)


def _common_ranges(
    regions: list[list[sp.Set]],
    variable: sp.Symbol,
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...] | None:
    """Entries for the intersection of several unions of ranges and points."""
    try:
        found = _intersection(regions)
    except Exception:
        return None
    if found.has(sp.Min, sp.Max):
        # Ends that couldn't be compared.
        return None
    return _ranges(found, variable, context, constants)


def _intersection(regions: list[list[sp.Set]]) -> sp.Set:
    """The values in the union of the sets of each of `regions`, in all of them: by
    their pieces in order (see `_common`), or as sympy intersects their unions where
    the pieces can't be told exactly."""
    common: list[_Span] | None = None
    for sets in regions:
        if any(_is_everything(one) for one in sets):
            continue
        pieces = _spans(sets)
        if pieces is not None and common is not None:
            pieces = _common(common, pieces)
        if pieces is None:
            break
        common = pieces
    else:
        return sp.S.Reals if common is None else _set_of(common)
    found: sp.Set = sp.S.Reals
    for sets in regions:
        found = found.intersect(sp.Union(*sets))
    return found


def _values_holding(
    relations: tuple[Relational, ...],
    solved: Relational,
    values: list[sp.Basic],
    variable: sp.Symbol,
    context: Context,
    bounds: tuple[sp.Basic, sp.Basic],
) -> tuple[sp.Basic, ...] | None:
    """The `values` that solve the equation `solved`, those of them that may be in
    `bounds` and at which the other `relations` hold, each with the conditions on the
    parameters it holds under; None if one of the relations is undecided at one."""
    answers = []
    for value in values:
        if _outside(value, bounds):
            continue
        conditions = []
        for other in relations:
            if other is solved:
                continue
            held = _held_at(other, variable, value, context)
            if held is None:
                return None
            if held is sp.false:
                break
            if held is not sp.true:
                conditions.append(held)
        else:
            answers.append(Vector(_equated(variable, value, context), *conditions))
    return tuple(answers)


def _outside(value: sp.Basic, bounds: tuple[sp.Basic, sp.Basic]) -> bool:
    """Whether `value` is known not to be a real number in `[low, high]`, the ends
    compared by enclosures."""
    low, high = bounds
    try:
        return (
            value.is_extended_real is False
            or proved_sign(value - low) == -1
            or proved_sign(high - value) == -1
        )
    except Exception:
        return False


def _held_at(
    relation: Relational, variable: sp.Symbol, value: sp.Basic, context: Context
) -> sp.Basic | None:
    """Whether `relation` holds where `variable` is `value`: true or false where that is
    decided exactly, the relation there where it depends on the parameters, None
    where it is a number left undecided. A relation undefined there doesn't hold."""
    try:
        left = relation.lhs.xreplace({variable: value})
        right = relation.rhs.xreplace({variable: value})
        difference = left - right
    except Exception:
        return None
    if difference.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return sp.false
    if difference.free_symbols:
        at = _relation(relation.func, left, right)
        truth = _side_truth(at)
        if truth is not None:
            return sp.true if truth else sp.false
        if isinstance(relation, sp.Equality):
            return unsolved_equation(difference, context)
        return oriented(_written(at, context))
    zero = _number_zero(difference)
    if isinstance(relation, (sp.Equality, sp.Unequality)):
        if zero is None:
            return None
        return sp.true if zero == isinstance(relation, sp.Equality) else sp.false
    sign = 0 if zero else proved_sign(difference)
    if sign is None:
        return None
    return relation.func(sp.Integer(sign), sp.Integer(0))


def _number_zero(value: sp.Basic) -> bool | None:
    """Whether the number `value` is zero, or None where that can't be decided exactly:
    it is zero where simplification makes it so, and nonzero where an enclosure proves
    its real or its imaginary part positive or negative."""
    try:
        if any(
            part is not None and proved_sign(part) is not None
            for part in _coordinates(value)
        ):
            return False
        return True if _zero_decided(value, None) else None
    except Exception:
        return None


def _side_truth(relation: Relational) -> bool | None:
    """Whether a relation in none of the variables holds for every value of the
    parameters (True), for none (False), or is a condition on them (None)."""
    if isinstance(relation, sp.Equality):
        return _vanishes_identically(_residual(relation))
    evaluated = _evaluated(relation)
    if evaluated is sp.true:
        return True
    if evaluated is sp.false:
        return False
    return None


def _conjuncts(entry: sp.Basic) -> tuple[sp.Basic, ...]:
    """The relations of an entry of a system's solution."""
    return entry.args if isinstance(entry, Vector) else (entry,)


def _numerically(
    part: _Unwritten,
    residuals: list[sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    context: Context,
    real: bool,
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solutions of a reduced system whose eliminating polynomial has no radical
    roots, in numbers: its roots are found numerically and substituted back, equation
    by equation, a polynomial in one remaining unknown branching on its roots. None if
    an unknown can't be reached so.

    A branch is kept only where every equation of the reduced system and every one of
    the system itself (`residuals`) vanishes at it to the working precision: a root of
    one equation of the reduced system need not solve the others in the same unknown.

    The work is done at twice the digits shown, so the values substituted back keep
    the digits of the answer.
    """
    working = context.with_precision(
        Precision.APPROXIMATE, 2 * context.precision_digits + GUARD
    )
    branches: list[dict[sp.Symbol, sp.Basic]] = [{}]
    pending = list(part)
    while pending:
        progressed = False
        for relation in list(pending):
            variable, value = relation
            grown: list[dict[sp.Symbol, sp.Basic]] = []
            for known in branches:
                found = _completed(variable, value, known, chosen, working, real)
                if found is None:
                    break
                grown.extend(found)
            else:
                branches = grown
                pending.remove(relation)
                progressed = True
        if not progressed:
            return None
    if any(set(chosen) - set(known) for known in branches):
        return None
    digits = context.precision_digits + GUARD
    return [
        {
            variable: _approximate_number(value, context)
            for variable, value in known.items()
        }
        for known in branches
        if all(_negligible(residual, known, digits) for residual in residuals)
    ]


def _completed(
    variable: sp.Symbol | None,
    value: sp.Basic,
    known: dict[sp.Symbol, sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    working: Context,
    real: bool,
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """`known` extended by one relation of a reduced system, `v = value` or `value = 0`,
    as the branches it splits into, or None if the relation has more than one unknown
    left."""
    written = value
    value = value.xreplace(known)
    unknown = [symbol for symbol in chosen if symbol not in known and value.has(symbol)]
    if variable is not None:
        if unknown:
            return None
        return [{**known, variable: _approximate_number(value, working)}]
    if not unknown:
        digits = working.precision_digits // 2
        return [known] if _negligible(written, known, digits) else []
    if len(unknown) != 1:
        return None
    polynomial = _polynomial(sp.expand(value), unknown[0])
    if polynomial is None or polynomial.degree() < 1:
        return None
    roots = _polynomial_roots(polynomial, working, real)
    if roots is None:
        return None
    return [{**known, unknown[0]: root} for root in roots]


def _negligible(
    expression: sp.Basic, known: dict[sp.Symbol, sp.Basic], digits: int
) -> bool:
    """Whether `expression` is zero at the approximate values `known` to `digits` digits
    of the largest of its terms."""
    try:
        terms = sp.Add.make_args(sp.expand(expression))
        sizes = [
            abs(complex(term.xreplace(known).evalf(digits + GUARD))) for term in terms
        ]
        total = abs(complex(expression.xreplace(known).evalf(digits + GUARD)))
    except Exception:
        return False
    return total <= max(sizes, default=0.0) * 10.0 ** -digits


# SymPy issue, still in 1.15.0rc3: linsolve decides consistency without simplifying in the
# parameters: `[a - cos(t)**2 - 1, a - 2 + sin(t)**2]` in `a` is EmptySet, though it holds
# for every t. (The split is needed regardless for systems like `[a - x, a - y]`.)
def _dependent_conditions(
    residuals: list[sp.Basic], chosen: tuple[sp.Symbol, ...]
) -> tuple[list[sp.Basic], list[sp.Basic]] | None:
    """A linear system that `linsolve` finds inconsistent, split into the equations that
    are consistent and the residuals of the others at their solution, which are free of
    the variables: `[a - x, a - y]` is `[a - x]` and `[x - y]`. None if the split fails.

    `linsolve` decides consistency for values of the parameters and calls in them that
    are unrelated, so an equation that follows from the others only for some values, or
    only through an identity it doesn't know, is inconsistent to it. Each residual left
    is a condition on the parameters: the system holds exactly where they vanish.
    """
    unknowns = list(reversed(chosen))
    independent: list[sp.Basic] = []
    values: dict[sp.Symbol, sp.Basic] = {}
    left: list[sp.Basic] = []
    try:
        for residual in residuals:
            found = sp.linsolve([*independent, residual], unknowns)
            if isinstance(found, sp.FiniteSet) and len(found.args) == 1:
                independent.append(residual)
                values = dict(zip(unknowns, found.args[0], strict=True))
                continue
            if found is not sp.S.EmptySet:
                return None
            condition = sp.cancel(sp.together(residual.xreplace(values)))
            if condition.has(*chosen):
                return None
            left.append(condition)
    except Exception:
        return None
    return independent, left


def _vanishes_identically(residual: sp.Basic) -> bool | None:
    """Whether a residual free of the variables is zero for every value of the
    parameters, False if it is for none, None if that is undecided. `COS(t)^2 +
    SIN(t)^2 - 1` is zero, `x - y` undecided."""
    known = residual.is_zero
    if known is None and reach.manageable(residual, nodes=200, power=64):
        try:
            return sp.simplify(residual).is_zero
        except Exception:
            return None
    return known


def _small_system(residuals: list[sp.Basic], variables: Sequence[sp.Symbol]) -> bool:
    """Whether to compute additional elimination orders of a polynomial system.

    The size of an elimination basis can grow exponentially with the number of
    variables, even when every input polynomial has low degree.
    """
    return (
        len(variables) <= 4
        and len(residuals) <= 12
        and all(reach.manageable(r, nodes=128, power=12, bits=256) for r in residuals)
        and sum(reach.expanded_terms(r) for r in residuals) <= 128
    )


def _inconsistent(residuals: list[sp.Basic], chosen: tuple[sp.Symbol, ...]) -> bool:
    """Whether a system has no solution for any value of the parameters.

    Two residuals differing by a nonzero constant after rational scaling cannot
    both vanish, regardless of the parameters. Otherwise check whether the numerators
    generate the unit ideal in the variables and parameters together. A Groebner
    basis of `[1]` rules out every solution, even at special parameter values.

    Only eliminate from systems rational in all symbols. Functions of the parameters
    can be related in ways the basis doesn't know, as `TAN(a)*COS(2*a)` is to `COS(a)`.
    """
    offsets = {}
    for residual in residuals:
        offset, rest = residual.as_independent(*residual.free_symbols, as_Add=True)
        if rest == 0:
            continue
        if rest.is_Add:
            scale, rest = rational_content(rest)
        else:
            scale, rest = rest.as_coeff_Mul(rational=True)
        if rest.could_extract_minus_sign():
            scale, rest = -scale, -rest
        offset /= scale
        if rest in offsets and positivity.nonzero(offset - offsets[rest]):
            return True
        offsets[rest] = offset

    # SymPy issue, still in 1.15.0rc3: groebner over EX gets the basis `[1]` for
    # consistent systems, as in `lex_basis`.
    parameters = sorted(
        set().union(*(residual.free_symbols for residual in residuals)) - set(chosen),
        key=sp.default_sort_key,
    )
    variables = (*chosen, *parameters)
    if not _small_system(residuals, variables):
        return False
    if not all(
        residual.is_rational_function(*residual.free_symbols) for residual in residuals
    ):
        return False
    try:
        basis = lex_basis(residuals, variables, rational=True)
    except Exception:
        return False
    return basis.exprs == [1]


def lex_basis(
    residuals: Sequence[sp.Basic], chosen: Sequence[sp.Symbol], rational: bool = False
) -> sp.GroebnerBasis:
    """The reduced Groebner basis of the numerators of `residuals`, lexicographic with
    `chosen[0] > chosen[1] > ...`; other symbols are coefficients.

    Raises when a numerator is not a polynomial in `chosen`, and with `rational` also
    when a coefficient is not a rational function of the other symbols with rational
    coefficients: over constants like `COT(161*pi/900)` the basis can't tell zero from
    not.
    """
    polynomials = [
        sp.Poly(sp.fraction(sp.together(residual))[0], *chosen)
        for residual in residuals
    ]
    # SymPy issue, still in 1.15.0rc3: groebner over EX can't tell a zero coefficient
    # from a nonzero one: `[x*(sin(q)**2 + cos(q)**2) - 1, x - 1]` with
    # `q = 161*pi/900` gets the basis `[1]`, though x = 1 solves it.
    if rational and not all(
        _rational_domain(polynomial.domain) for polynomial in polynomials
    ):
        raise ValueError("coefficients not rational")
    return sp.groebner(polynomials, *chosen, order="lex")


def _rational_domain(domain) -> bool:
    """Whether polynomial coefficients in `domain` are rational, or polynomials or
    quotients of them in parameters with rational coefficients."""
    if domain.is_ZZ or domain.is_QQ:
        return True
    if domain.is_PolynomialRing or domain.is_FractionField:
        return domain.dom.is_ZZ or domain.dom.is_QQ
    return False


def _with_arbitrary_values(
    mapping: dict[sp.Symbol, sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    constants: _Constants,
) -> dict[sp.Symbol, sp.Basic]:
    """A solution with each chosen variable it leaves free given a fresh `@k` constant,
    in its own entry and in the values written in it: `[x^2 + y^2 = t^2]` solved for
    `x`, `y` and `t` has `x = @1, y = @2, t = SQRT(@1^2 + @2^2)`.
    """
    free = [variable for variable in chosen if variable not in mapping]
    if not free:
        return mapping
    arbitrary = {variable: constants.fresh() for variable in free}
    return {
        variable: arbitrary[variable]
        if variable in arbitrary
        else mapping[variable].xreplace(arbitrary)
        for variable in chosen
    }


def _inequalities(
    relations: tuple[Relational, ...],
    chosen: tuple[sp.Symbol, ...],
    context: Context,
    constants: _Constants,
) -> tuple[sp.Basic, ...]:
    """A system with an inequality in it, solved into ranges of a single variable.

    `[x > 1, x < 3]` is `1 < x < 3`. A system in several variables is a region, which no
    list of solutions describes: it is left unsolved, and so is one with a periodic
    relation, which `reduce_inequalities` solves in one period only.

    Derive 6.10 gives `x = pi` for `SOLVE(SIN(x) = 0 AND x > 1, x)`. Rederive leaves it
    unsolved, as `SIN(x) = 0 AND x - 1 > 0`: `x = pi` leaves out `2*pi`, `3*pi` and every
    later multiple of `pi`, which satisfy both relations as well. This departure is the
    maintainer's decision, made after reviewing Derive's answer; don't change it to follow
    Derive without asking.
    """
    joined = Vector(*relations)
    if len(chosen) != 1:
        return _unsolvable(joined, context)
    (variable,) = chosen
    if periodic(joined, variable):
        return _unsolvable(joined, context)
    try:
        reduced = sp.reduce_inequalities(
            [_evaluated(relation) for relation in relations], [variable]
        )
    except Exception:
        return _unsolvable(joined, context)
    entries = _reduced(reduced, variable, context, constants)
    return _unsolvable(joined, context) if entries is None else entries


def _linear(
    residuals: list[sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    constants: _Constants,
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solution of a system linear in the chosen variables, or None if `linsolve`
    rejects it. An empty list means the system is inconsistent.

    The variables are passed in reverse because `linsolve` leaves the last one free and
    the original parametrizes the first: `[x + 3*y = 1, 2*x + 6*y = 2]` is `[x = @1, y
    = (1 - @1)/3]`. Free variables become fresh `@k` constants.
    """
    try:
        found = sp.linsolve(residuals, list(reversed(chosen)))
        if found is sp.S.EmptySet and any(
            residual.has(TrigonometricFunction) for residual in residuals
        ):
            # SymPy issue, still in 1.15.0rc3: linsolve treats trigonometric
            # coefficients as unrelated, so `[x*tan(phi) - 1, x*sin(phi) - cos(phi)]` is
            # EmptySet; in sines and cosines of single angles it finds the solution.
            written = [sp.expand_trig(TR2(residual)) for residual in residuals]
            found = sp.linsolve(written, list(reversed(chosen)))
    except Exception:
        return None
    if not isinstance(found, sp.Set):
        return None
    if found is sp.S.EmptySet:
        return []
    if not isinstance(found, sp.FiniteSet) or len(found.args) != 1:
        return None
    values = dict(zip(reversed(chosen), found.args[0]))
    arbitrary = {
        variable: constants.fresh()
        for variable in chosen
        if values.get(variable) == variable
    }
    return [
        {variable: value.xreplace(arbitrary) for variable, value in values.items()}
    ]


_Unwritten = list[tuple[sp.Symbol | None, sp.Basic]]
"""What remains of a system once its written solutions are listed: `(v, value)` for `v =
value`, `(None, polynomial)` for `polynomial = 0`."""


def _nonlinear(
    residuals: list[sp.Basic], chosen: tuple[sp.Symbol, ...], numeric: bool = False
) -> tuple[list[dict[sp.Symbol, sp.Basic]], list[_Unwritten]] | None:
    """A system `linsolve` refused, solved as far as `solve` can, beyond what the original
    handles: the solutions, and the equations of those that can't be written (see
    `_split`). None means "nothing found", not "no solutions".

    A rational system is solved over the complexes, as a single equation is: `solve`
    would otherwise drop the roots it can prove non-real for real variables, but keep
    those it can't, so `[x^5 + x + y = 0, y = 1]` lost the roots of `x^2 + x + 1` while
    keeping the complex ones of the cubic factor.

    A constant like `COT(161*pi/900)` is solved for as a parameter: `solve` would try
    to find the number field it lies in, and fail.
    """
    circled = _on_circles(residuals, chosen, numeric)
    if circled is not None:
        return circled
    # SymPy behavior, as documented: solve with real symbols drops the roots it proves
    # non-real and returns those it can't decide: for `[x**5 + x + y, y - 1]` it drops the
    # roots of `x**2 + x + 1` but keeps the non-real ones of `x**3 - x**2 + 1`. Discussed
    # in https://github.com/sympy/sympy/issues/12561.
    plain = {variable: sp.Dummy(variable.name) for variable in chosen}
    if not all(residual.is_rational_function(*chosen) for residual in residuals):
        plain = {variable: variable for variable in chosen}
    # SymPy issue, still in 1.15.0rc3: solve raises NotAlgebraic on a polynomial system
    # with a coefficient like `cot(161*pi/900)`.
    calls = {
        call
        for residual in residuals
        for call in residual.atoms(sp.Function)
        if call.is_number
    }
    constants = {call: sp.Dummy("constant") for call in sp.ordered(calls)}
    plain.update(constants)
    back = {stand_in: variable for variable, stand_in in plain.items()}
    residuals = [residual.xreplace(plain) for residual in residuals]
    stand_ins = tuple(plain[variable] for variable in chosen)
    # The split first: where it applies, `solve` would try to write the roots that have no
    # radicals, which for a system of six Lagrange equations takes minutes.
    # SymPy limitation, still in 1.15.0rc3: solve doesn't finish in a minute on `[2*x1*(l
    # + 1) - 2*x2, 2*x2*(u + 1) - 2*x1 + 6*u, 2*y1*(4*l + 1) - 2*y2, 2*y2*(u + 1) - 2*y1 -
    # 4*u, x1**2 + 4*y1**2 - 4, (x2 + 3)**2 + (y2 - 2)**2 - 49]`. Covered by
    # https://github.com/sympy/sympy/issues/27624.
    split = _split_reordered(residuals, stand_ins, numeric)
    if split is None:
        try:
            found = sp.solve(residuals, list(stand_ins), dict=True)
        except Exception:
            return None
        split = ([dict(mapping) for mapping in found], [])
    solutions, remaining = split
    if not (solutions or remaining):
        return None
    return (
        [
            {back[key]: value.xreplace(back) for key, value in mapping.items()}
            for mapping in solutions
            if all(key in back for key in mapping)
        ],
        [
            [
                (None if key is None else back[key], value.xreplace(back))
                for key, value in part
            ]
            for part in remaining
        ],
    )


#: The trigonometric functions of an angle in its cosine and sine.
_IN_COSINE_AND_SINE: dict[type, Callable[[sp.Basic, sp.Basic], sp.Basic]] = {
    sp.sin: lambda cosine, sine: sine,
    sp.cos: lambda cosine, sine: cosine,
    sp.tan: lambda cosine, sine: sine / cosine,
    sp.cot: lambda cosine, sine: cosine / sine,
    sp.sec: lambda cosine, sine: 1 / cosine,
    sp.csc: lambda cosine, sine: 1 / sine,
}


# SymPy limitation, still in 1.15.0rc3: solve inverts a trigonometric function in a
# system to its principal value only: `solve([y - sin(x), y - cos(x)], [x, y])` is `x =
# pi/4` without `x = -3*pi/4`, and `[a*cos(b) - 1, a*sin(b) - 1]` loses `a = -sqrt(2)`.
def _on_circles(
    residuals: list[sp.Basic], chosen: tuple[sp.Symbol, ...], numeric: bool
) -> tuple[list[dict[sp.Symbol, sp.Basic]], list[_Unwritten]] | None:
    """A system in which some chosen variables occur only as angles, solved as the
    rational system in their cosines and sines, with every solution of it; None where
    that doesn't apply or the angles can't be written exactly.

    A variable `t` qualifies when every function of it is a trigonometric function of
    an integer multiple of `k*t` plus a constant, for a number `k`. The multiples are
    expanded into powers of the cosine `c` and sine `s` of `k*t`, and `c^2 + s^2 = 1`
    joins the system: each of its solutions has exactly one angle up to a multiple of
    `2*pi`, the one whose `#e^(#i*k*t)` is `c + #i*s`. So each solution gives the
    family of the angle in `(-pi, pi]` and its multiples of `2*pi`, each angle with its
    own arbitrary integer, and families of one angle with the same other values are
    merged (see `_merged_along`): `[a*COS(b) = 1, a*SIN(b) = 1]` is `a = SQRT(2), b =
    pi/4 + 2*n*pi` and `a = -SQRT(2), b = -3*pi/4 + 2*n*pi`, and in `[TAN(t) = 1, y =
    2]` the solutions a half turn apart make `t = pi/4 + n*pi`. Within bounds, each
    angle is the one in `(-pi, pi]`, for the caller to place.

    Derive 6.10 leaves `SOLVE([a*COS(b) = 1, a*SIN(b) = 1], [a, b])` unsolved. Rederive
    gives the solutions above: a correct answer, each solution checkable by
    substitution, where Derive gives none. This departure is the maintainer's decision,
    made after reviewing Derive's answer; don't change it to follow Derive without asking.
    """
    angles: dict[sp.Symbol, tuple[sp.Basic, sp.Dummy, sp.Dummy]] = {}
    for variable in chosen:
        calls = {
            call
            for residual in residuals
            for call in residual.atoms(TrigonometricFunction)
            if call.has(variable)
        }
        if not calls:
            continue
        step = _angle_step(calls, variable, chosen)
        if step is None:
            return None
        angles[variable] = (step, sp.Dummy("c"), sp.Dummy("s"))
    if not angles:
        return None
    angle = sp.Dummy("angle")
    replaced: dict[sp.Basic, sp.Basic] = {}
    for variable, (step, cosine, sine) in angles.items():
        for call in {
            call
            for residual in residuals
            for call in residual.atoms(TrigonometricFunction)
            if call.has(variable)
        }:
            if type(call) not in _IN_COSINE_AND_SINE:
                return None
            argument = call.args[0].xreplace({variable: angle / step})
            plain = {sp.cos(angle): cosine, sp.sin(angle): sine}
            try:
                written = _IN_COSINE_AND_SINE[type(call)](
                    sp.expand_trig(sp.cos(argument)).xreplace(plain),
                    sp.expand_trig(sp.sin(argument)).xreplace(plain),
                )
            except Exception:
                return None
            if written.has(angle):
                return None
            replaced[call] = written
    written = [residual.xreplace(replaced) for residual in residuals]
    unknowns = tuple(
        part
        for variable in chosen
        for part in (angles[variable][1:] if variable in angles else (variable,))
    )
    # A function of the parameters is a constant to the system, solved for as a symbol.
    # SymPy limitation, still in 1.15.0rc3: solve rewrites `cos(v)**2` into `cos(2*v)`
    # and divides by `2*sin(v) + cos(v)`, which may be zero, in the solutions of
    # `[3*t - c*cos(v), 3*s - c*sin(v), -t - 2*s - o, c**2 + o**2 - 1]`.
    constants = {
        call: sp.Dummy("constant")
        for residual in written
        for call in residual.atoms(sp.Function)
        if call.free_symbols and not call.has(*unknowns)
    }
    back = {stand_in: call for call, stand_in in constants.items()}
    written = [residual.xreplace(constants) for residual in written]
    if any(
        residual.has(*angles) or not residual.is_rational_function(*unknowns)
        for residual in written
    ):
        return None
    circles = [cosine**2 + sine**2 - 1 for _, cosine, sine in angles.values()]
    found = _nonlinear([*written, *circles], unknowns, numeric)
    if found is None or found[1]:
        return None
    stand_ins = {part for _, *parts in angles.values() for part in parts}
    points: list[tuple[dict[sp.Symbol, sp.Basic], dict[sp.Symbol, sp.Basic]]] = []
    for mapping in found[0]:
        if any(value.has(*stand_ins) for value in mapping.values()):
            return None
        mapping = {
            key: _with_signs_bounded(value.xreplace(back))
            for key, value in mapping.items()
        }
        if any(
            cosine not in mapping or sine not in mapping
            for _, cosine, sine in angles.values()
        ):
            return None
        solution = {
            variable: value for variable, value in mapping.items() if variable in chosen
        }
        points.append((solution, mapping))
    if _WITHIN.get() is not None:
        # Each angle in `(-pi, pi]`, for the caller to place in the bounds.
        solutions: list[dict[sp.Symbol, sp.Basic]] = []
        for solution, mapping in points:
            for variable, (step, cosine, sine) in angles.items():
                turn = _angle(mapping[cosine], mapping[sine], False)
                if turn is None:
                    return None
                solution[variable] = turn / step
            if solution not in solutions:
                solutions.append(solution)
        return solutions, []
    found: list[dict[sp.Symbol, sp.Basic | _Family]] = []
    for solution, mapping in points:
        placed: dict[sp.Symbol, sp.Basic | _Family] = dict(solution)
        for variable, (step, cosine, sine) in angles.items():
            turn = _angle(mapping[cosine], mapping[sine], False)
            if turn is None:
                return None
            placed[variable] = _Family(
                sp.expand_mul(turn / step), sp.expand_mul(2 * sp.pi / step)
            )
        found.append(placed)
    for variable in angles:
        found = _merged_along(found, variable)
    solutions = []
    for placed in found:
        solution = {
            variable: value.member(_integer_of(variable))
            if isinstance(value, _Family)
            else value
            for variable, value in placed.items()
        }
        if solution not in solutions:
            solutions.append(solution)
    return solutions, []


def _merged_along(
    found: list[dict[sp.Symbol, sp.Basic | _Family]], variable: sp.Symbol
) -> list[dict[sp.Symbol, sp.Basic | _Family]]:
    """Solutions of a system with the families of `variable` merged where the other
    values are the same (see `_merged_families`): `[SIN(x)^2 = 1, y = 2]` has the
    solutions `x = pi/2 + 2*n*pi` and `x = -pi/2 + 2*n*pi` with `y = 2`, which are `x =
    pi/2 + n*pi` with `y = 2`."""
    groups: list[tuple[dict[sp.Symbol, sp.Basic | _Family], list[_Family]]] = []
    for solution in found:
        others = {key: value for key, value in solution.items() if key != variable}
        for group, families in groups:
            if group == others:
                families.append(solution[variable])
                break
        else:
            groups.append((others, [solution[variable]]))
    merged = []
    for others, families in groups:
        for family in _merged_families(families, [])[0]:
            merged.append({**others, variable: family})
    return merged


def _angle_step(
    calls: set[sp.Basic], variable: sp.Symbol, chosen: tuple[sp.Symbol, ...]
) -> sp.Basic | None:
    """The number `k` of which the coefficient of `variable` in every argument of
    `calls` is an integer multiple, the largest such; None where an argument isn't
    linear in `variable` with a numeric coefficient, or holds another chosen variable.
    """
    slopes = []
    for call in calls:
        if len(call.args) != 1:
            return None
        (argument,) = call.args
        slope = argument.diff(variable)
        if not slope.is_number or slope == 0:
            return None
        if (argument - slope * variable).has(*chosen):
            return None
        slopes.append(slope)
    first = slopes[0]
    ratios = [slope / first for slope in slopes]
    if not all(ratio.is_Rational for ratio in ratios):
        return None
    numerators = math.gcd(*(int(ratio.p) for ratio in ratios))
    denominators = math.lcm(*(int(ratio.q) for ratio in ratios))
    return first * sp.Rational(numerators, denominators)


def _angle(cosine: sp.Basic, sine: sp.Basic, halved: bool) -> sp.Basic | None:
    """The angle in `(-pi, pi]` with `cosine` and `sine`, or with `halved` the one in
    `(-pi/2, pi/2]` a multiple of `pi` from it; None where the signs that place it
    can't be told exactly.

    With the cosine negative and the sine's sign unknown, the angle is written in
    `(pi/2, 3*pi/2)`: a member of its family, if not the one nearest the origin.
    """
    if _imaginary(cosine) or _imaginary(sine):
        return _nonreal_angle(cosine, sine)
    across = _angle_sign(cosine)
    if across is None:
        return None
    if across == 0:
        if halved:
            return sp.pi / 2
        up = _angle_sign(sine)
        return None if not up else up * sp.pi / 2
    slope = sp.atan(sp.cancel(sine / cosine))
    if across > 0 or halved:
        return slope
    return slope - sp.pi if _angle_sign(sine) == -1 else slope + sp.pi


def _nonreal_angle(cosine: sp.Basic, sine: sp.Basic) -> sp.Basic:
    """A non-real angle with `cosine` and `sine`: of the values a single equation in SIN
    or COS gives (see `_principal_families`), the first proved to have both, those of
    the function with the real value first, as `pi/2 - #i*LN(SQRT(3) + 2)` for a sine of
    2; otherwise the angle whose
    `#e^(#i*t)` is `c + #i*s`, with its real part in `(-pi, pi]`, which has both by
    construction."""
    sine_arc = arc_off_the_line(sp.asin(sine))
    cosine_arc = arc_off_the_line(sp.acos(cosine))
    candidates = [sine_arc, sp.pi - sine_arc, cosine_arc, -cosine_arc]
    if _imaginary(sine):
        # Those of the real cosine first, which are written with its logarithm.
        candidates = candidates[2:] + candidates[:2]
    for angle in candidates:
        try:
            if all(
                sp.simplify(
                    sp.expand_complex(function(angle) - value).rewrite(sp.exp)
                ).is_zero
                is True
                for function, value in ((sp.cos, cosine), (sp.sin, sine))
            ):
                return angle
        except Exception:
            continue
    return sp.expand_mul(-sp.I * sp.log(cosine + sp.I * sine))


def _angle_sign(value: sp.Basic) -> int | None:
    """The sign of a real `value`, told exactly, or None: of a number by an enclosure
    or, for zero, its minimal polynomial; of anything else by sympy's assumptions, with
    the signs of its sums that `_bounded_sums` tells."""
    if value.free_symbols:
        signed = _bounded_sums(value)
        value = value.xreplace(
            {part: sign * stand_in for part, (sign, stand_in) in signed.items()}
        )
        if value.is_zero:
            return 0
        if value.is_extended_positive:
            return 1
        if value.is_extended_negative:
            return -1
        return None
    if value.has(sp.I):
        return None
    sign = positivity.sign(value)
    if sign is not None:
        return sign
    try:
        if sp.expand(value) == 0:
            return 0
        if value.is_algebraic and sp.minimal_polynomial(value).is_Symbol:
            return 0
    except Exception:
        return None
    return None


def _with_signs_bounded(value: sp.Basic) -> sp.Basic:
    """`value` with the powers of its sums whose sign `_bounded_sums` tells taken
    apart as that sign allows: `SQRT(1/(COS(v)^2 + 9))` is `1/SQRT(COS(v)^2 + 9)`."""
    signed = _bounded_sums(value)
    if not signed:
        return value
    return value.xreplace(
        {part: sign * stand_in for part, (sign, stand_in) in signed.items()}
    ).xreplace({stand_in: sign * part for part, (sign, stand_in) in signed.items()})


def _bounded_sums(value: sp.Basic) -> dict[sp.Basic, tuple[int, sp.Dummy]]:
    """The sign, and a positive symbol, for each sum in `value` that is a polynomial
    with rational coefficients in sines and cosines of real arguments, and whose bounds,
    with each of those between -1 and 1, exclude zero: `COS(v)^2 + 4*COS(v)*SIN(v) + 9`
    is at least 5. The bounds are rational, so the comparisons that find them are exact.
    """
    signed: dict[sp.Basic, tuple[int, sp.Dummy]] = {}
    for part in value.atoms(sp.Add):
        calls = part.atoms(sp.sin, sp.cos)
        if not calls or not all(call.args[0].is_extended_real for call in calls):
            continue
        plain = {call: sp.Dummy() for call in calls}
        try:
            polynomial = sp.Poly(part.xreplace(plain), *plain.values())
            if not polynomial.domain.is_QQ and not polynomial.domain.is_ZZ:
                continue
            bounded = polynomial.as_expr().xreplace(
                {stand_in: sp.AccumBounds(-1, 1) for stand_in in plain.values()}
            )
        except Exception:
            continue
        if not isinstance(bounded, sp.AccumBounds):
            continue
        if bounded.min > 0:
            signed[part] = (1, sp.Dummy(positive=True))
        elif bounded.max < 0:
            signed[part] = (-1, sp.Dummy(positive=True))
    return signed


#: The size, in operations, of a radical root of an eliminating polynomial of degree
#: above 4 beyond which it is treated as a root without radicals.
_WRITTEN_ROOT = 60


def _split_reordered(
    residuals: list[sp.Basic], chosen: tuple[sp.Symbol, ...], numeric: bool = False
) -> tuple[list[dict[sp.Symbol, sp.Basic]], list[_Unwritten]] | None:
    """`_split` of a polynomial system with the variables in the order of `chosen`, or,
    where that leaves some solutions as equations, in the first other order in which
    it writes every one; with none, in the order of `chosen`.

    Which solutions are written depends on the variable eliminated to: for `[4*x^3 -
    2*t*x - 4*y + 2*t = 0, -4*x + 4*y^3 - 2*t*y + 2*t = 0, (x - 1)^2 + (y - 1)^2 = 9]`
    the eliminant in `t` is a quadratic times a cubic, and all eight solutions are
    written, but the one in `y` is a quadratic times an irreducible sextic, which
    leaves six as equations. Each order's split has every solution of the system in
    one of its parts, so one in which every part is written is all of them, whichever
    order gives it, and their number is checked exactly besides (see `_all_written`);
    the solutions are written in the order of `chosen` all the same, since each is a
    value for each variable. Splits from different orders aren't mixed: their parts
    don't partition the solutions alike. The orders tried put each other variable
    last in turn, from the first, the rest in their listed order: with the reduced
    basis in shape position, as it generically is, the order of the others doesn't
    change what can be written. Only small systems try alternate orders.
    Numeric solving finishes the equations instead.
    """
    split = _split(residuals, chosen, numeric)
    if numeric or split is None or not split[1] or not _small_system(residuals, chosen):
        return split
    for variable in chosen[:-1]:
        order = (*(other for other in chosen if other != variable), variable)
        found = _split(residuals, order, complete=True)
        if found is not None:
            return found
    return split


# SymPy issue, still in 1.15.0rc3: solve silently drops the solutions whose last variable
# is a root of an eliminant factor without radicals:
# `[x**2*y + 3*y*z - 4, 2*y**2 - 3*x**2*z + 1, 2*y*z**2 - z**2 - 1]` gets 6 solutions,
# none of them on the quintic factor. Reported as
# https://github.com/sympy/sympy/issues/23637.
def _split(
    residuals: list[sp.Basic],
    chosen: tuple[sp.Symbol, ...],
    numeric: bool = False,
    complete: bool = False,
) -> tuple[list[dict[sp.Symbol, sp.Basic]], list[_Unwritten]] | None:
    """A polynomial system split by the factors of its eliminating polynomial, when some
    have no radicals for their roots. When none lacks them, the solutions from
    `_from_eliminants` where a factor is above quadratic; where it gives none, a system
    without parameters or a variable in a denominator split all the same, the branch
    of each factor above quadratic written by `_branch_written` or else left as its
    equations; or else None. With `complete`, the solutions only where every one is
    written, `solve` writing them where no factor is above quadratic; otherwise None.

    `solve` drops the solutions whose last variable is a root of such a factor without a
    word. For `[x^2*y + 3*y*z = 4, 2*y^2 - 3*x^2*z = -1, 2*y*z^2 - z^2 = 1]` the lex
    basis eliminates to `(z - 1)*(3*z^2 - 2*z + 1)*q(z)`, `q` a quintic. The solutions
    on the other factors are solved from the basis joined with their product; those on
    each factor without radicals are the reduced basis joined with it, each element
    written as `v = value` where linear in its leading variable `v`: `[3*x^2 + r(z) = 0,
    y = s(z), q(z) = 0]`. Each solution of the system is in exactly one of the parts.

    With `numeric`, for an answer in numbers, every factor is such a part once one is.

    A system with a variable in a denominator, or whose parts can't be solved, gives
    nothing at all: it is left unsolved rather than answered in part.
    """
    try:
        basis = lex_basis(residuals, chosen)
    except Exception:
        return None
    last = chosen[-1]
    eliminants = [
        polynomial
        for polynomial in basis.exprs
        if polynomial.free_symbols & set(chosen) == {last}
    ]
    if not eliminants:
        return None
    try:
        _, factors = sp.factor_list(eliminants[0], last)
    except Exception:
        return None
    written: list[sp.Basic] = []
    unwritten: list[sp.Basic] = []
    for factor, _ in factors:
        degree = sp.degree(factor, last)
        if degree < 1:
            continue
        found = sp.roots(factor, last)
        roots = sum(found.values())
        if degree > 4 and any(sp.count_ops(root) > _WRITTEN_ROOT for root in found):
            # Radicals this large, from a polynomial that decomposes, make the
            # substitution into the rest of the basis take minutes. SymPy limitation,
            # still in 1.15.0rc3: solve substitutes them back for minutes, as on the
            # Lagrange system in `_nonlinear`.
            roots = 0
        (written if roots == degree else unwritten).append(factor)
    if complete and unwritten:
        return None
    denominators = any(
        sp.fraction(sp.together(residual))[1].has(*chosen) for residual in residuals
    )
    # The factors above quadratic whose roots have radicals, where their branches are
    # solved one at a time (see `_branch_written`).
    radical: list[sp.Basic] = []
    if not unwritten:
        above = [factor for factor in written if sp.degree(factor, last) > 2]
        if not above and not complete:
            return None
        if above:
            found = _from_eliminants(basis, chosen, residuals)
            if found is not None:
                return found, []
            if denominators or any(e.free_symbols - set(chosen) for e in basis.exprs):
                return None
            # SymPy limitation, still in 1.15.0rc3: solve substitutes a cubic's roots
            # into the whole basis and recomputes it over their field, which for the
            # Lagrange system in `_by_formula` doesn't end in minutes.
            radical = above
            written = [factor for factor in written if factor not in radical]
            unwritten = radical
    if numeric:
        # The solutions will be numbers, which the reduced bases give every one of:
        # `solve` on the factors with radicals may miss some, or take minutes. SymPy
        # issue, still in 1.15.0rc3: the slow solve of the Lagrange system in
        # `_nonlinear`.
        unwritten, written = written + unwritten, []
    unsolved = None if complete else ([], [])
    if denominators:
        return unsolved
    # The branches first, where `complete` gives up soonest.
    branches: list[dict[sp.Symbol, sp.Basic]] = []
    remaining: list[_Unwritten] = []
    for factor in unwritten:
        try:
            part = lex_basis([*basis.exprs, factor], chosen)
        except Exception:
            return unsolved
        if factor in radical and not numeric:
            found = _branch_written(part.exprs, chosen)
            if found is not None:
                branches.extend(found)
                continue
        if complete:
            return None
        remaining.append([_solved_for_leading(e, chosen) for e in part.exprs])
    solutions: list[dict[sp.Symbol, sp.Basic]] = []
    if written:
        try:
            found = sp.solve(
                [*basis.exprs, sp.Mul(*written)], list(chosen), dict=True
            )
        except Exception:
            return unsolved
        if not found:
            return unsolved
        solutions = [dict(mapping) for mapping in found]
    solutions += branches
    if complete and not _all_written(solutions, basis, chosen):
        return None
    return solutions, remaining


def _all_written(
    solutions: list[dict[sp.Symbol, sp.Basic]],
    basis: sp.GroebnerBasis,
    chosen: tuple[sp.Symbol, ...],
) -> bool:
    """Whether `solutions` are every solution of the system with the reduced `basis`,
    each written in radicals: a value for every variable, none a `CRootOf`, and as many
    distinct ones as the basis allows with multiplicity (see `_solution_count`), so
    that `solve`, which may drop solutions without a word (see `_split`), dropped none.
    """
    distinct: list[dict[sp.Symbol, sp.Basic]] = []
    for mapping in solutions:
        if set(mapping) != set(chosen) or any(
            value.has(sp.RootOf) for value in mapping.values()
        ):
            return False
        if mapping not in distinct:
            distinct.append(mapping)
    return len(distinct) == _solution_count(list(basis.exprs), [], chosen)


def _branch_written(
    elements: list[sp.Basic], chosen: tuple[sp.Symbol, ...]
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solutions of the branch of a polynomial system with the reduced basis
    `elements`, on a factor of its eliminant whose roots have radicals: by formula
    where `_by_formula` applies, otherwise by `solve` for at most four solutions.
    Return None where neither works, for the branch to stay as its equations.

    Substituting radicals back through the basis can take minutes on larger
    branches. Solutions are taken only when there are as many as the basis
    allows with multiplicity, the number of monomials it doesn't reduce (see
    `_solution_count`). SymPy issue, still in 1.15.0rc3: solve may drop solutions
    without a word (see `_split`), and for the branch of `[x^2 + y^2 + z = 1, x - y^3 =
    -2, z^3 - z = 1]`, whose `y` is a root of a sextic, it returns none.

    Where `_by_formula` applies but its values are too large to write, `solve` isn't
    tried: it would write the same roots of the factor into the same polynomials.
    """
    try:
        found = _by_formula(elements, chosen)
    except _Oversized:
        return None
    if found is not None:
        return found

    if not _small_system(elements, chosen):
        return None
    count = _solution_count(elements, [], chosen)
    if count is None or count > 4:
        return None
    try:
        found = sp.solve(elements, list(chosen), dict=True)
    except Exception:
        return None
    if not found or len(found) != count:
        return None
    if any(set(mapping) != set(chosen) for mapping in found):
        return None
    return [dict(mapping) for mapping in found]


#: The size, in operations, of a value written by `_by_formula` beyond which its branch
#: is left as its equations, and of a candidate root in `_from_eliminants` beyond which
#: it doesn't apply. The largest written for the Lagrange system in `_by_formula` has
#: 159. The values of 1260 operations on the branch of the quartic factor of `[4*x^3 -
#: 4*y - 2*t*x = 0, 4*y^3 - 4*x - 8*t*y = 0, x^2 + 4*y^2 = 9]` make solutions of 13,000
#: characters, which their normal form and the ordering of their terms take over half a
#: minute to write.
_WRITTEN_BRANCH = 400


class _Oversized(Exception):
    """A branch has too many solutions or their formulas are too large to write."""


def _by_formula(
    elements: list[sp.Basic], chosen: tuple[sp.Symbol, ...]
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solutions of a branch of a polynomial system, written from its reduced basis
    `elements` where that is triangular: one element with each chosen variable `v` as
    its leading variable, with a numeric leading coefficient in `v`, the last one's
    polynomial with radical roots and each other one of degree at most 3 in `v`
    or a shifted fourth power equated to a constant in `v`. None
    where it isn't, or where a solution might be written twice or a formula might
    divide by zero. Raises `_Oversized` for excessive growth of the formulas or
    number of branches.

    Each variable is written in the last one, `t`, from the bottom up: the values of
    those after it are substituted into its element, each coefficient, a polynomial in
    `t` and the radicals written so far, is reduced modulo the last element `f`, and
    the element is solved by formula. The roots of `f` are substituted at the end. The
    Lagrange system `[4*x^3 - 2*t*x - 4*y + 2*t = 0, -4*x + 4*y^3 - 2*t*y + 2*t = 0, (x
    - 1)^2 + (y - 1)^2 = 9]` has the branch `[t^2 - 50*t + 6*x + 6*y + 306, t^2*y +
    2*t^2 - 50*t*y - 97*t + 6*y^2 + 306*y + 564, f]` on the cubic factor `f` of its
    eliminant. The discriminant of its quadratic in `y` reduces to `-36*(t^2 - 49*t +
    283)`, so `y = -t^2/12 + 25*t/6 - 51/2 +- SQRT(-t^2 + 49*t - 283)/2`, and `x` is the
    same with the other sign.

    No value is tested for zero. The leading coefficients are numbers, so each element
    has as many roots by its formula as its degree, wherever the variables after it are
    a solution. They are distinct where its discriminant, a polynomial in those
    variables, has no zero in common with their elements, as a Groebner basis of `[1]`
    proves; so the solutions written are distinct, and they are every solution of the
    branch. Cardano's formula for a cubic `w^3 + p*w + q` divides by a cube root that
    is zero only where `p` is, which is proved the same way never to happen. If
    `p` vanishes identically, take the three cube roots of `-q` directly.
    """
    last = chosen[-1]
    leading: dict[sp.Symbol, sp.Poly] = {}
    for element in elements:
        variable = next((v for v in chosen if element.has(v)), None)
        if variable is None or variable in leading:
            return None
        try:
            polynomial = sp.Poly(element, variable)
        except sp.PolynomialError:
            return None
        if not polynomial.LC().is_number:
            return None
        if variable != last and polynomial.degree() > 4:
            return None
        leading[variable] = polynomial
    if set(leading) != set(chosen):
        return None
    # Each formula extends every partial assignment by the degree of its
    # equation. Leave the entire branch as equations if it grows too large.
    if math.prod(poly.degree() for poly in leading.values()) > 128:
        raise _Oversized
    factor = leading[last].as_expr()
    if factor.free_symbols != {last}:
        return None
    roots = _values(factor, last)
    if not isinstance(roots, sp.FiniteSet) or len(roots) != leading[last].degree():
        return None
    for index, variable in enumerate(chosen[:-1]):
        polynomial = leading[variable]
        if polynomial.degree() < 2:
            continue
        after = chosen[index + 1 :]
        later = [leading[other].as_expr() for other in after]
        if polynomial.degree() == 4:
            # Only a shifted fourth power has a direct formula here.
            a, b, c, d, _ = polynomial.all_coeffs()
            shift = b / (4*a)
            if not shift.is_Rational or c != 6*a*shift**2 or d != 4*a*shift**3:
                return None
        nonzero = [sp.discriminant(polynomial.as_expr(), variable)]
        if polynomial.degree() == 3:
            p, _, _ = _depressed(polynomial.all_coeffs())
            if p != 0:
                nonzero.append(p)
        try:
            if any(
                sp.groebner([*later, value], *after, order="lex").exprs != [1]
                for value in nonzero
            ):
                return None
        except Exception:
            return None
    branches: list[dict[sp.Symbol, sp.Basic]] = [{}]
    for variable in reversed(chosen[:-1]):
        grown = []
        for branch in branches:
            coefficients = [
                _reduced_modulo(coefficient.xreplace(branch), factor, last)
                for coefficient in leading[variable].all_coeffs()
            ]
            if None in coefficients:
                return None
            values = _formula_roots(coefficients, factor, last)
            if values is None:
                return None
            grown.extend({**branch, variable: value} for value in values)
        branches = grown
    solutions = []
    for root in roots.args:
        for branch in branches:
            solution = {last: root}
            for variable in chosen[:-1]:
                value = branch[variable].xreplace({last: root})
                if sp.count_ops(value) > _WRITTEN_BRANCH:
                    raise _Oversized
                solution[variable] = value
            solutions.append(solution)
    return solutions


def _depressed(coefficients: list[sp.Basic]) -> tuple[sp.Basic, sp.Basic, sp.Basic]:
    """`p`, `q` and the shift `s` of the cubic with `coefficients`, highest first,
    written as `w^3 + p*w + q` in `w = v + s`."""
    a, b, c, d = coefficients
    return (
        (3 * a * c - b**2) / (3 * a**2),
        (2 * b**3 - 9 * a * b * c + 27 * a**2 * d) / (27 * a**3),
        b / (3 * a),
    )


def _formula_roots(
    coefficients: list[sp.Basic], factor: sp.Basic, variable: sp.Symbol
) -> list[sp.Basic] | None:
    """The roots of a linear, quadratic, cubic or shifted fourth power equation
    with `coefficients`, highest first,
    the first a number and the others in `variable` and radicals, by formula, each
    polynomial in them reduced modulo `factor` (see `_reduced_modulo`)."""

    def reduced(expression: sp.Basic) -> sp.Basic | None:
        return _reduced_modulo(expression, factor, variable)

    def root(expression: sp.Basic, n: int) -> sp.Basic:
        return sp.root(sp.factor_terms(expression), n)

    if len(coefficients) == 2:
        high, low = coefficients
        return [sp.expand(-low / high)]
    if len(coefficients) == 3:
        high, middle, low = coefficients
        square = reduced(middle**2 - 4 * high * low)
        if square is None:
            return None
        return [
            sp.expand(-middle / (2 * high)) + sign * root(square, 2) / (2 * high)
            for sign in (-1, 1)
        ]
    if len(coefficients) == 5:
        a, b, _, _, e = coefficients
        shift = b / (4*a)
        fourth = root(shift**4 - e/a, 4)
        return [unit * fourth - shift for unit in (1, -1, sp.I, -sp.I)]
    p, q, shift = (reduced(part) for part in _depressed(coefficients))
    if p is None or q is None or shift is None:
        return None
    unities = [sp.S.One, (-1 + sp.sqrt(3) * sp.I) / 2, (-1 - sp.sqrt(3) * sp.I) / 2]
    if p == 0:
        cube = root(-q, 3)
        return [unity * cube - shift for unity in unities]
    square = reduced(q**2 / 4 + p**3 / 27)
    if square is None:
        return None
    cube = root(-q / 2 + root(square, 2), 3)
    return [unity * cube - p / (3 * unity * cube) - shift for unity in unities]


def _reduced_modulo(
    expression: sp.Basic, factor: sp.Basic, variable: sp.Symbol
) -> sp.Basic | None:
    """`expression`, a polynomial in `variable` and in radicals of polynomials in it,
    with the coefficient of each product of radicals reduced modulo `factor`; None
    where it isn't such a polynomial."""
    if not reach.manageable(expression):
        raise _Oversized
    expanded = sp.expand(expression)
    radicals = {
        power: sp.Dummy()
        for power in expanded.atoms(sp.Pow)
        if power.has(variable) and not power.exp.is_Integer
    }
    back = {stand_in: power for power, stand_in in radicals.items()}
    try:
        if not radicals:
            return sp.rem(expanded, factor, variable)
        polynomial = sp.Poly(expanded.xreplace(radicals), *back)
        return sp.Add(
            *(
                sp.rem(coefficient, factor, variable)
                * sp.Mul(*(s**k for s, k in zip(back, monomial)))
                for monomial, coefficient in polynomial.terms()
            )
        ).xreplace(back)
    except Exception:
        return None


#: How many combinations of roots to match before solving the branches separately.
_ROOT_COMBINATIONS = 1024


def _from_eliminants(
    basis: sp.GroebnerBasis, chosen: tuple[sp.Symbol, ...], residuals: list[sp.Basic]
) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The solutions of a rational system with finitely many, each variable's value
    written as a root of its own eliminating polynomial, or None where that doesn't
    apply or the solutions aren't told apart.

    Solving the basis by substitution writes a variable through the roots of the
    variables after it: in `[a + b + c = 3, a^2 + b^2 + c^2 = 9, a^3 + b^3 + c^3 = 24]`
    the cubic for `c` is solved by Cardano with complex cube roots, and `b` from a
    quadratic in that. Each of `a`, `b` and `c` is a root of `t^3 - 3*t^2 + 1`, which a
    single equation writes in cosines; the solutions are the combinations of such
    roots at which every element of the basis vanishes.

    A combination at which a numeric value of an element is clearly nonzero is
    rejected. The rest are the solutions when there are as many as the system has,
    which is counted exactly (see `_solution_count`); otherwise some combination
    numbers can't reject is not a solution, and None is returned. So is None where a
    root is larger than `_WRITTEN_BRANCH`: evaluating combinations of such roots takes
    minutes, and the solutions they make take minutes more to write.
    """
    if not _small_system(residuals, chosen):
        return None
    if any(
        sp.fraction(sp.together(residual))[1].has(*chosen) for residual in residuals
    ):
        return None
    elements = list(basis.exprs)
    if any(element.free_symbols - set(chosen) for element in elements):
        return None
    if not all(_rational_domain(sp.Poly(e, *chosen).domain) for e in elements):
        return None
    eliminants: list[sp.Basic] = []
    candidates: dict[sp.Symbol, list[sp.Basic]] = {}
    for variable in chosen:
        order = (*(other for other in chosen if other != variable), variable)
        try:
            ordered = basis if order == chosen else lex_basis(elements, order)
        except Exception:
            return None
        found = [e for e in ordered.exprs if e.free_symbols == {variable}]
        if not found:
            return None
        eliminants.append(found[0])
        roots = _values(found[0], variable)
        if not isinstance(roots, sp.FiniteSet):
            return None
        if any(sp.count_ops(root) > _WRITTEN_BRANCH for root in roots.args):
            return None
        candidates[variable] = list(roots.args)
    count = _solution_count(elements, eliminants, chosen)
    if count is None:
        return None
    # A univariate element vanishes at every root of the eliminant, which divides it.
    checked = [element for element in elements if len(element.free_symbols) > 1]
    points: list[dict[sp.Symbol, sp.Basic]] = [{}]
    remaining = _ROOT_COMBINATIONS
    for variable in reversed(chosen):
        remaining -= len(points) * len(candidates[variable])
        if remaining < 0:
            return None
        known = {variable, *points[0]}
        now = [
            element
            for element in checked
            if variable in element.free_symbols and element.free_symbols <= known
        ]
        extended = []
        for assigned in points:
            for value in candidates[variable]:
                point = {**assigned, variable: value}
                try:
                    if any(abs(sp.N(e.xreplace(point), 30)) > 1e-15 for e in now):
                        continue
                except Exception:
                    return None
                extended.append(point)
                if len(extended) > count:
                    return None
        if not extended:
            return None
        points = extended
    if len(points) != count:
        return None
    return [{variable: point[variable] for variable in chosen} for point in points]


#: The most monomials `_solution_count` enumerates.
_COUNTED_MONOMIALS = 10000


def _solution_count(
    elements: list[sp.Basic], eliminants: list[sp.Basic], chosen: tuple[sp.Symbol, ...]
) -> int | None:
    """The number of distinct solutions of the system with the basis `elements`, given
    an eliminating polynomial in each variable, or None if too many monomials to count.

    The ideal joined with the squarefree part of each eliminant is radical, and has
    the same solutions; their number is the count of monomials that its basis
    doesn't reduce, those divisible by no leading monomial.
    """
    try:
        squarefree = [sp.sqf_part(eliminant) for eliminant in eliminants]
        radical = lex_basis([*elements, *squarefree], chosen)
        leading = [sp.Poly(e, *chosen).monoms(order="lex")[0] for e in radical.exprs]
    except Exception:
        return None
    bounds = []
    for index in range(len(chosen)):
        powers = [
            monomial[index]
            for monomial in leading
            if all(k == 0 for j, k in enumerate(monomial) if j != index)
        ]
        if not powers:
            return None
        bounds.append(min(powers))
    if math.prod(bounds) > _COUNTED_MONOMIALS:
        return None
    return sum(
        1
        for monomial in itertools.product(*(range(bound) for bound in bounds))
        if not any(all(m >= k for m, k in zip(monomial, lead)) for lead in leading)
    )


def _solved_for_leading(
    polynomial: sp.Basic, chosen: tuple[sp.Symbol, ...]
) -> tuple[sp.Symbol | None, sp.Basic]:
    """A basis element as `(v, value)` when linear in its leading variable `v` with a
    coefficient free of the chosen variables, else as `(None, polynomial)`."""
    leading = next(variable for variable in chosen if polynomial.has(variable))
    poly = sp.Poly(polynomial, leading)
    if poly.degree() == 1:
        coefficient, rest = poly.all_coeffs()
        if not coefficient.has(*chosen):
            return leading, sp.expand(-rest / coefficient)
    return None, polynomial


# -- numbers -----------------------------------------------------------------


def _numeric(
    residual: sp.Basic,
    variable: sp.Symbol,
    low: sp.Basic,
    high: sp.Basic,
    context: Context,
) -> tuple[sp.Basic, ...]:
    """Every real root in `[low, high]`, for Approximate precision.

    Unlike Derive, all of a polynomial's roots are returned. Anything else gives one
    root, as `numeric_roots` finds it; an equation whose search neither finds a root
    nor proves there is none is returned unsolved.
    """
    roots = numeric_roots(residual, variable, context, True, (low, high))
    if roots is None:
        return _unsolved(residual, context)
    return tuple(_equated(variable, root, context) for root in roots)


def numeric_roots(
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    real: bool = False,
    bounds: tuple[sp.Basic, sp.Basic] | None = None,
) -> list[sp.Basic] | None:
    """The roots `NSOLVE` finds for `residual = 0`, a function of `variable` alone, or
    None if the search found none without proving that there is none.

    A polynomial gives every distinct root (`_polynomial_roots`), only the real ones
    with `real` and only those in `bounds` with bounds. Its real roots are isolated
    exactly and the nonreal ones make up its degree, so that list is complete; where
    they can't be found that way, the answer is None. Anything
    else gives one real root: the leftmost one a scan of `bounds` detects, or without
    bounds that of the first window of `[-10, 10]`, `[-20, 20]`, ... that holds one.
    Where the scan detects none, interval arithmetic searches the whole range (see
    `_explored`): it finds roots too close together for the scan to see a sign change
    between them, and an empty list is its proof that the range holds no root.

    One root for anything but a polynomial is Derive's contract: "given a polynomial
    equation with numeric coefficients, NSOLVE and NSOLUTIONS return all the real and
    complex solutions to the equation. However, for any other type of equation, NSOLVE
    and NSOLUTIONS return only one solution" (Derive 6 help, Solving Equations
    Numerically), and another root is found by giving bounds that exclude the known
    ones. Derive programs depend on it: `RHS(NSOLVE(u, x))` is their way to the number,
    and `RHS` of a disjunction of several roots is not a number. The scan could report
    every sign change it passes, but that list would hold whichever roots its step
    happens to separate, written like the complete list a polynomial gives. So the rule
    is that several roots are given only where the list is known to be complete.

    Which root is ours. Derive doesn't document its choice, and its answers follow no
    rule found: Derive 6.10 gives `x = 0` for `NSOLVE(3*x*COS(x) - SIN(x) = 0, x)`, `x =
    7.811334475` with the bounds 1 and 10, the last of the three roots between them, and
    `x = -3.665191456`, which is `-7*pi/6`, for `NSOLVE(SIN(x) = 1/2, x)`. Rederive gives
    the leftmost root found, which is at least the same every time: -7.811334475,
    1.324194449 and -9.948376736 for those three.

    Derive 6.10 gives one root for a polynomial with bounds as well: `x = 0` for
    `NSOLVE(x^3 - x = 0, x, -2, 2)` and `[0]` for its NSOLUTIONS. Rederive gives all three
    roots, -1, 0 and 1: every root within the bounds, that list being complete, where
    Derive picks one.

    Both departures are the maintainer's decision, made after reviewing Derive's answers;
    don't change them to follow Derive without asking. The doubling window is the one the
    Derive 3 manual describes for Mixed mode.
    """
    polynomial = _number_polynomial(residual, variable)
    if polynomial is not None:
        return _polynomial_roots(polynomial, context, real, bounds)
    if _calls_defined(residual, context):
        return _pointwise_roots(residual, variable, context, bounds)
    low, high = bounds if bounds is not None else (-sp.oo, sp.oo)
    first, last = _number(low), _number(high)
    if first is None or last is None or not first < last:
        return None
    if bounds is None:
        found = _searched(residual, variable, context)
    elif _finite(*bounds):
        root = _bracketed(residual, variable, low, high, context)
        found = None if root is None else (_equated(variable, root, context),)
    else:
        found = _unbounded(residual, variable, low, high, context)
    if found:
        return [entry.rhs for entry in found]
    search = _explored(residual, variable, low, high, context)
    if search.root is not None:
        return [search.root]
    return [] if search.rootless else None


def _calls_defined(residual: sp.Basic, context: Context) -> bool:
    """Whether `residual` holds a call of a defined function that stands, as a program
    over a variable does: substituting a number into it computes nothing."""
    return any(
        context.function(type(call).__name__) is not None
        for call in residual.atoms(AppliedUndef)
    )


#: How many points `_pointwise_roots` samples a range at, looking for a sign change,
#: and the program steps one point may take.
_POINTWISE_SAMPLES = 200
_POINTWISE_STEPS = 2_000


def _pointwise_roots(
    residual: sp.Basic,
    variable: sp.Symbol,
    context: Context,
    bounds: tuple[sp.Basic, sp.Basic] | None,
) -> list[sp.Basic] | None:
    """One real root of a residual holding calls of defined functions, found by
    evaluating it anew at each point with its programs running, as a plot does (see
    `plot_form.Pointwise`), or None if none is found.

    The range, `bounds` or else `[-10, 10]` quadrupled until one turns up, is sampled
    for a sign change between two values, which `_root_between` narrows to a root or
    rejects. Finding none proves nothing, so the answer is then None, never empty.
    """
    from rederive.engine.from_sympy import from_sympy
    from rederive.engine.plot_form import Pointwise

    try:
        node = from_sympy(residual, context).node
    except Exception:
        return None
    digits = context.precision_digits + GUARD
    # Past the digits the root is narrowed to, so that the signs there are right.
    working = context.with_precision(Precision.APPROXIMATE, digits + 5)
    pointwise = Pointwise([node], working, [variable.name], _POINTWISE_STEPS)

    def value(point) -> _Value | None:
        (found,) = pointwise.at(_exact(point))
        if found is None or not cmath.isfinite(found):
            return None
        if abs(found.imag) > 1e-9 * max(1.0, abs(found.real)):
            return None
        # A program computes in floats: its 0 has no sign.
        if found.real == 0:
            return _UNSIGNED
        return _Value(1 if found.real > 0 else -1, mpmath.mpf(abs(found.real)))

    if bounds is not None:
        first, last = _number(bounds[0]), _number(bounds[1])
        if first is None or last is None or not first < last:
            return None
        if math.isinf(first) or math.isinf(last):
            return None
        windows = [(first, last)]
    else:
        windows = []
        reach = _REACH
        while reach <= _REACH_CAP:
            windows.append((-reach, reach))
            reach *= 4
    for low, high in windows:
        root = _sign_change(value, low, high, digits)
        if root is not None:
            return [_approximate(_exact(root), context)]
    return None


def _sign_change(
    value: Callable[[float], _Value | None], low: float, high: float, digits: int
) -> mpmath.mpf | None:
    """The leftmost root of `value` that a scan of `[low, high]` brackets, or None (see
    `_pointwise_roots`). A point whose sign can't be told is passed over."""
    step = (high - low) / _POINTWISE_SAMPLES
    before: tuple[float, int] | None = None
    for index in range(_POINTWISE_SAMPLES + 1):
        point = high if index == _POINTWISE_SAMPLES else low + index * step
        here = value(point)
        if here is None or here.sign is None:
            continue
        if before is not None and before[1] != here.sign:
            root = _root_between(value, before[0], point, digits)
            if root is not None:
                return root
        before = (point, here.sign)
    return None


def _number_polynomial(residual: sp.Basic, variable: sp.Symbol) -> sp.Poly | None:
    """`residual` as a polynomial in `variable` of degree at least 1 with number
    coefficients, or None."""
    polynomial = _polynomial(residual, variable)
    if polynomial is None or polynomial.degree() < 1:
        return None
    if any(not coefficient.is_number for coefficient in polynomial.all_coeffs()):
        return None
    return polynomial


def _polynomial_roots(
    polynomial: sp.Poly,
    context: Context,
    real: bool,
    bounds: tuple[sp.Basic, sp.Basic] | None = None,
) -> list[sp.Basic] | None:
    """Every distinct root of a polynomial with number coefficients, approximated; with
    `real` only its real roots, and with `bounds` only the real roots in them. None if
    the roots couldn't be found or told apart, which proves nothing.

    The polynomial is made square-free and factored exactly first, so a multiple root
    is one root and a linear factor gives its root exactly: `3*x - 4` gives 4/3. A
    decimal coefficient is taken as the rational it stands for. Which roots are real,
    and which real ones lie in the bounds, is decided exactly (see `_real_intervals`
    and `_side`), so a real root is never written with an imaginary part, nor a
    nonreal one without one, however close the roots lie, and a root at a bound is in.

    The roots come in the order `SOLUTIONS` lists solutions in (see `_ordered`).
    """
    approximate = any(
        coefficient.has(sp.Float) for coefficient in polynomial.all_coeffs()
    )
    try:
        exact = _exact_polynomial(polynomial)
        # The coefficient domain treats sin(t) and cos(t) as independent.
        # For a quadratic p, 4*a*p = p'² - discriminant. Simplifying the
        # discriminant first exposes both (x - sin(t))² and nearby pairs
        # of distinct roots to exact factorization.
        if exact.degree() == 2 and not exact.domain.is_Numerical:
            discriminant = exact.discriminant()
            if exact.has(sp.sin) and exact.has(sp.cos):
                discriminant = sp.trigsimp(discriminant)
            if discriminant.has(sp.log):
                # Express log(6) in terms of log(2) and log(3) before
                # testing for cancellation in a difference of squares.
                discriminant = bounded(
                    discriminant,
                    lambda d: sp.expand(sp.expand_log(d, factor=True)),
                )
            if discriminant == 0:
                exact = exact.diff()
            elif discriminant.is_Rational:
                exact = exact.diff() ** 2 - discriminant
        # Multiple angles give the coefficient domain many generators.
        # Reduce them before even computing the square-free part, whose
        # polynomial gcd can otherwise grow prohibitively large in
        # SymPy 1.14 and 1.15.0rc3, even for a quintic.
        linear: list[sp.Basic] = []
        if exact.degree() > 2 and exact.has(sp.sin, sp.cos):
            linear = _wave_roots(exact) or []
            if not linear and len(exact.atoms(sp.sin, sp.cos)) > 4:
                # The gcd in the unreduced generators has the same growth
                # even where some of the roots resist factorization.
                return None
        factors = [] if linear else exact.sqf_part().factor_list()[1]
    except Exception:
        return None
    real = real or bounds is not None
    found: list[sp.Basic] = []
    for factor, _ in factors:
        if factor.degree() < 1:
            continue
        if factor.degree() == 1:
            slope, offset = factor.all_coeffs()
            linear.append(-offset / slope)
            continue
        roots = _approximate_roots(factor, context, real, bounds)
        if (
            roots is None
            and (factor.degree() <= 2 or factor.degree() < exact.degree())
            and factor.has(sp.sin, sp.cos)
        ):
            recovered = _wave_roots(factor)
            if recovered:
                linear.extend(recovered)
                continue
        if roots is None:
            return None
        found.extend(roots)

    seen: dict[sp.Basic, list[sp.Basic]] = {}
    for root in linear:
        roots = _linear_root(root, context, real, bounds, approximate)
        if roots is None:
            return None
        if roots and not exact.domain.is_Numerical:
            # The coefficient domain can treat log(6), log(2) and
            # log(3) as independent. A rounded match is only a reason
            # to check the original numbers for an exact identity.
            previous = seen.setdefault(roots[0], [])
            if any(_same_root(root, other) for other in previous):
                continue
            previous.append(root)
        found.extend(roots)
    # Two isolating intervals can still give the same rounded number,
    # as in poly_roots.dfw. Keep one entry for each distinct root.
    return _in_order(found)


def _same_root(left: sp.Basic, right: sp.Basic) -> bool:
    """Whether the roots of two different linear factors are provably equal."""
    difference = left - right
    if difference.is_Add and difference.has(sp.atan):
        difference = bounded(difference, trigonometry.arc_tangent_sum)
    return bounded(difference, sp.simplify) == 0


def _wave_roots(factor: sp.Poly) -> list[sp.Basic] | None:
    """Recover repeated roots hidden by angle identities. For instance,
    expanding (x - sin(1))² (x - cos(1)) introduces cos(3) and sin(2).
    Over a single generator exp(i) the factors separate again. Require
    the whole polynomial to split, then restore real sines and cosines
    so checks of reality and interval membership can use them."""
    try:
        if factor.degree() > 12 or not reach.manageable(factor.as_expr(), nodes=256):
            return None
        expression = factor.as_expr().rewrite(sp.sin, sp.cos, sp.exp)
        if not reach.manageable(expression, nodes=512, power=64):
            return None
        # A multiple angle k becomes a power of exp(i) of degree k, even if
        # there are just two exponentials in the expression.
        calls = expression.atoms(sp.exp)
        if len(calls) > 16 or any(
            abs(call.args[0].as_coeff_Mul()[0]) > 128 for call in calls
        ):
            return None
        waves = sp.Poly(expression, factor.gen)
        if len(getattr(waves.domain, "symbols", ())) > 4:
            return None
        reduced = waves.sqf_part()
        if waves.degree() != factor.degree() or reduced.degree() >= factor.degree():
            return None
        _, factors = reduced.factor_list()
        if any(f.degree() != 1 for f, _ in factors):
            return None
        return [
            sp.expand(sp.expand(-f.TC() / f.LC()).rewrite(sp.exp, sp.sin))
            for f, _ in factors
        ]
    except (
        sp.polys.polyerrors.BasePolynomialError,
        ArithmeticError,
        ValueError,
        TypeError,
        NotImplementedError,
        RecursionError,
    ):
        return None


def _exact_polynomial(polynomial: sp.Poly) -> sp.Poly:
    """`polynomial` with each float coefficient replaced by the rational it stores,
    over the smallest domain holding its coefficients exactly: `SQRT(2)` makes an
    algebraic field, where arithmetic decides zero exactly, not an expression domain.
    """
    coefficients = [
        sp.nsimplify(coefficient, rational=True)
        if coefficient.has(sp.Float)
        else coefficient
        for coefficient in polynomial.all_coeffs()
    ]
    try:
        return sp.Poly(coefficients, polynomial.gen, extension=True)
    except Exception:
        return sp.Poly(coefficients, polynomial.gen)


def _linear_root(
    root: sp.Basic,
    context: Context,
    real: bool,
    bounds: tuple[sp.Basic, sp.Basic] | None,
    approximate: bool,
) -> list[sp.Basic] | None:
    """The root of a linear factor, exact where it is rational or `#i` and the
    polynomial had no decimal coefficient, as a list of the one root, or none if it is
    not real and `real` or outside `bounds`; None if that can't be decided."""
    if real:
        imaginary = _number_sign(sp.im(root))
        if imaginary is None:
            return None
        if imaginary:
            return []
    if bounds is not None:
        low, high = bounds
        above = low == -sp.oo or _number_sign(root - low)
        below = high == sp.oo or _number_sign(high - root)
        if above is None or below is None:
            return None
        if above < 0 or below < 0:
            return []
    exact = not approximate and (root.is_Rational or root in (sp.I, -sp.I))
    return [root if exact else _approximate_number(root, context)]


def _approximate_roots(
    factor: sp.Poly,
    context: Context,
    real: bool,
    bounds: tuple[sp.Basic, sp.Basic] | None,
) -> list[sp.Basic] | None:
    """The roots of a square-free polynomial of degree 2 or more, approximated (the
    real ones with `real`, those in `bounds` with bounds), or None if they couldn't be
    found.

    The real roots come from exact isolating intervals (`_real_intervals`); with a
    coefficient that isn't real, they are those of the greatest common divisor of the
    real and the imaginary part, the polynomials of the coefficients' real and
    imaginary parts. The other roots are computed numerically, as many as the degree
    leaves (`_nonreal_roots`), so every root is there once and each nonreal one is
    known to be nonreal. Where only real roots are asked for, nonreal ones aren't
    computed at all.
    """
    parts = [sp.sympify(c).as_real_imag() for c in factor.all_coeffs()]
    imaginary = [_number_sign(part) for _, part in parts]
    if None in imaginary:
        return None
    symmetric = not any(imaginary)
    if symmetric:
        divisor = factor
    else:
        try:
            divisor = _exact_polynomial(
                sp.Poly([re for re, _ in parts], factor.gen)
            ).gcd(_exact_polynomial(sp.Poly([im for _, im in parts], factor.gen)))
        except Exception:
            return None
    intervals = _real_intervals(divisor, context)
    if intervals is None:
        return None
    if bounds is not None:
        kept = []
        for interval in intervals:
            sides = [_side(divisor, interval, bound) for bound in bounds]
            if None in sides:
                return None
            if sides[0] >= 0 and sides[1] <= 0:
                kept.append(interval)
        intervals = kept
    found = [_approximate_number((low + high) / 2, context) for low, high, _ in intervals]
    if real:
        return found
    nonreal = _nonreal_roots(
        factor, [(low + high) / 2 for low, high, _ in intervals], symmetric, context
    )
    return None if nonreal is None else found + nonreal


#: An isolating interval `(low, high, sign)` of a real root of a square-free
#: polynomial: the root is its only one in `[low, high]`, and `sign` is the sign of
#: the polynomial at `low`, nonzero unless `low == high` is the root itself.
_Isolated = tuple[sp.Rational, sp.Rational, int]


def _real_intervals(polynomial: sp.Poly, context: Context) -> list[_Isolated] | None:
    """Isolating intervals of every real root of a square-free polynomial with real
    coefficients, each narrower than the root's size by the digits shown and the
    guard, ascending; None if they couldn't be found.

    With rational coefficients the intervals are SymPy's, found and refined exactly.
    Otherwise the polynomial's real roots are counted with a Sturm sequence over its
    own coefficient domain, and the intervals are those of a rational approximation of
    the polynomial, each widened a little and checked to have a sign change of the
    polynomial itself across it: disjoint intervals with a sign change, as many as the
    count, hold one root each and are all of them. A sign is decided exactly where it
    is zero and by evaluation with SymPy's error bound otherwise (`_number_sign`).
    """
    if polynomial.degree() < 1:
        return []
    tolerance = sp.Rational(1, 10 ** (context.precision_digits + GUARD))
    if polynomial.domain in (sp.ZZ, sp.QQ):
        found = []
        for (low, high), _ in polynomial.intervals():
            refined = _refined(polynomial, low, high, tolerance)
            if refined is None:
                return None
            low, high = refined
            sign = _number_sign(polynomial.eval(low))
            if sign is None or (sign == 0) != (low == high):
                return None
            found.append((low, high, sign))
        return found
    count = _sturm_count(polynomial)
    if count is None:
        return None
    if count == 0:
        return []
    working = 2 * (context.precision_digits + GUARD) + 20
    for _ in range(3):
        found = _checked_intervals(polynomial, count, working, tolerance)
        if found is not None:
            return found
        working *= 2
    return None


def _checked_intervals(
    polynomial: sp.Poly, count: int, working: int, tolerance: sp.Rational
) -> list[_Isolated] | None:
    """The isolating intervals of `_real_intervals` from a rational approximation of
    `polynomial` to `working` digits, if they check out against the polynomial."""
    try:
        approximation = sp.Poly(
            [
                sp.Rational(str(sp.sympify(coefficient).evalf(working)))
                for coefficient in polynomial.all_coeffs()
            ],
            polynomial.gen,
        )
        intervals = approximation.intervals()
    except Exception:
        return None
    if len(intervals) != count:
        return None
    found: list[_Isolated] = []
    for (low, high), _ in intervals:
        refined = _refined(approximation, low, high, tolerance)
        if refined is None:
            return None
        low, high = refined
        width = max(high - low, abs(low) * tolerance, tolerance**2)
        low, high = low - width, high + width
        signs = [_number_sign(polynomial.eval(end)) for end in (low, high)]
        if None in signs:
            return None
        if signs[0] * signs[1] >= 0 or (found and found[-1][1] >= low):
            return None
        found.append((low, high, signs[0]))
    return found


def _refined(
    polynomial: sp.Poly, low: sp.Rational, high: sp.Rational, tolerance: sp.Rational
) -> tuple[sp.Rational, sp.Rational] | None:
    """An isolating interval of a square-free rational polynomial's root narrowed by
    bisection until its width is `tolerance` of its distance from 0, or None if that
    takes too long. The interval is one `Poly.intervals` gives: the root itself when
    `low == high`, otherwise the only root strictly between them, while an end may be
    another root, as `0` is in `(0, 1/3)` for `chebyshevt(15, x)`. The interval
    returned has no other root at its ends. Signs are computed exactly, in integers.
    """
    numerators = [sp.Rational(coefficient) for coefficient in polynomial.all_coeffs()]
    scale = math.lcm(*(int(coefficient.q) for coefficient in numerators))
    coefficients = [int(coefficient * scale) for coefficient in numerators]
    degree = len(coefficients) - 1
    slopes = [
        coefficient * (degree - power)
        for power, coefficient in enumerate(coefficients[:-1])
    ]

    def sign(point: Fraction, coefficients: list[int] = coefficients) -> int:
        top, bottom = point.numerator, point.denominator
        value = coefficients[0]
        for power, coefficient in enumerate(coefficients[1:], 1):
            value = value * top + coefficient * bottom**power
        return (value > 0) - (value < 0)

    first, last = Fraction(int(low.p), int(low.q)), Fraction(int(high.p), int(high.q))
    if first == last:
        return (low, high) if sign(first) == 0 else None
    # The sign just above `first`: at a root there, that of the slope, which a simple
    # root doesn't make zero.
    at_first = sign(first) or sign(first, slopes)
    if at_first == 0:
        return None
    # Whether an end is still a root other than the one isolated.
    on_root = [sign(first) == 0, sign(last) == 0]
    narrow = Fraction(int(tolerance.p), int(tolerance.q))
    for _ in range(_REFINEMENT):
        if (
            not any(on_root)
            and first * last > 0
            and last - first <= min(abs(first), abs(last)) * narrow
        ):
            return sp.Rational(first), sp.Rational(last)
        middle = Fraction(0) if first < 0 < last else (first + last) / 2
        at_middle = sign(middle)
        if at_middle == 0:
            return sp.Rational(middle), sp.Rational(middle)
        if at_middle == at_first:
            first, on_root[0] = middle, False
        else:
            last, on_root[1] = middle, False
    return None


#: The most bisections `_refined` makes of one interval.
_REFINEMENT = 20000


def _sturm_count(polynomial: sp.Poly) -> int | None:
    """The number of real roots of a square-free polynomial with real coefficients,
    by its Sturm sequence over its own coefficient domain, or None if a sign in it
    can't be decided."""
    try:
        field = polynomial if polynomial.domain.is_Field else polynomial.to_field()
        sequence = field.sturm()
    except Exception:
        return None
    signs = [_number_sign(member.LC()) for member in sequence]
    if None in signs or 0 in signs:
        return None
    at_minus = [sign * (-1) ** member.degree() for sign, member in zip(signs, sequence)]
    return _variations(at_minus) - _variations(signs)


def _variations(signs: list[int]) -> int:
    return sum(1 for first, second in itertools.pairwise(signs) if first != second)


def _side(polynomial: sp.Poly, interval: _Isolated, bound: sp.Basic) -> int | None:
    """The sign of `root - bound` for the root of `polynomial` in `interval`, or None
    if it can't be decided. That the root is the bound is decided exactly."""
    if bound == -sp.oo:
        return 1
    if bound == sp.oo:
        return -1
    low, high, sign = interval
    if low == high:
        return _number_sign(low - bound)
    below = _number_sign(bound - low)
    if below is None or below <= 0:
        return None if below is None else 1
    above = _number_sign(high - bound)
    if above is None or above <= 0:
        return None if above is None else -1
    value = _number_sign(polynomial.as_expr().subs(polynomial.gen, bound))
    if value is None or value == 0:
        return value
    # The polynomial keeps its sign at `low` from `low` up to the root.
    return 1 if value == sign else -1


def _number_sign(value: sp.Basic) -> int | None:
    """The sign of a real number, or None if it can't be decided.

    The sign is proved (see `positivity`), and zero is also decided by expanding the
    number, or for an algebraic number by its minimal polynomial.
    """
    value = sp.sympify(value)
    found = positivity.sign(value)
    if found is not None:
        return found
    try:
        if sp.expand(value) == 0:
            return 0
        if value.is_algebraic and sp.minimal_polynomial(value).is_Symbol:
            return 0
    except Exception:
        return None
    return None


def _nonreal_roots(
    factor: sp.Poly, real: list[sp.Rational], symmetric: bool, context: Context
) -> list[sp.Basic] | None:
    """The nonreal roots of a square-free polynomial whose real roots are `real`, or
    None if they couldn't be computed to the digits shown.

    All roots are computed together (mpmath's `polyroots`), the one nearest each real
    root is set aside, and the others are the nonreal ones. Each must be accurate to
    the digits shown and the guard in its imaginary part, which is known not to be
    zero, and in its real part unless that is negligible beside the root's size (then
    it is 0, as `#i` is). With real coefficients (`symmetric`) the nonreal roots come
    in conjugate pairs, written as such. Where that isn't reached, the working
    precision is doubled.
    """
    count = factor.degree() - len(real)
    if count == 0:
        return []
    digits = context.precision_digits + GUARD
    working = 2 * digits + 20
    parts = [sp.sympify(c).as_real_imag() for c in factor.all_coeffs()]
    for attempt in range(4):
        with mpmath.workdps(working):
            try:
                values = [
                    mpmath.mpc(*(mpmath.mpf(str(part.evalf(working))) for part in pair))
                    for pair in parts
                ]
                roots, error = mpmath.polyroots(
                    values,
                    maxsteps=200 << attempt,
                    cleanup=False,
                    extraprec=4 * working,
                    error=True,
                )
            except Exception:
                working *= 2
                continue
            remaining = list(roots)
            for root in real:
                value = mpmath.mpf(root.p) / root.q
                remaining.remove(min(remaining, key=lambda found: abs(found - value)))
            found = _nonreal_found(remaining, error, symmetric, digits, context)
            if found is not None:
                return found
        working *= 2
    return None


def _nonreal_found(
    roots: list, error, symmetric: bool, digits: int, context: Context
) -> list[sp.Basic] | None:
    """`roots`, nonreal roots computed with `error`, as numbers, if each is accurate to
    `digits` (see `_nonreal_roots`); with `symmetric` they must pair up as conjugates.
    """
    tolerance = mpmath.mpf(10) ** -digits
    if any(
        error > min(abs(root.imag), abs(root) * tolerance) * tolerance for root in roots
    ):
        return None
    if symmetric:
        upper = sorted((root for root in roots if root.imag > 0), key=_key)
        lower = sorted((mpmath.conj(root) for root in roots if root.imag < 0), key=_key)
        if len(upper) != len(lower) or any(
            abs(first - second) > 2 * error for first, second in zip(upper, lower)
        ):
            return None
        roots = upper
    found: list[sp.Basic] = []
    for root in roots:
        size = abs(root) * tolerance
        real = sp.S.Zero if abs(root.real) <= size else _rounded(root.real, context)
        value = real + _rounded(root.imag, context) * sp.I
        found += [value, sp.conjugate(value)] if symmetric else [value]
    return found


def _key(root) -> tuple:
    return (root.real, root.imag)


def _rounded(value, context: Context) -> sp.Rational:
    """An mpmath real as the rational with the digits shown (see `simplest_rational`)."""
    number = sp.Float(str(value), mpmath.mp.dps)
    return simplest_rational(number, context.precision_digits)


def _approximate_number(value: sp.Basic, context: Context) -> sp.Basic:
    """A number, real or complex, approximated part by part; a part far below the
    other's digits, the noise of evaluating a real or an imaginary value, is 0."""
    digits = context.precision_digits
    number = sp.sympify(value).evalf(digits + GUARD)
    re, im = sp.re(number), sp.im(number)
    size = max(abs(re), abs(im))
    if size == 0:
        return sp.S.Zero
    small = size * sp.Float(10) ** -(digits + GUARD)
    parts = [
        sp.S.Zero if abs(part) <= small else simplest_rational(part, digits)
        for part in (re, im)
    ]
    return parts[0] + parts[1] * sp.I


def _finite(low: sp.Basic, high: sp.Basic) -> bool:
    """Whether neither end of a search interval is infinite."""
    ends = (_number(low), _number(high))
    return not any(end is not None and math.isinf(end) for end in ends)


def _unbounded(
    residual: sp.Basic,
    variable: sp.Symbol,
    low: sp.Basic,
    high: sp.Basic,
    context: Context,
) -> tuple[sp.Basic, ...] | None:
    """A root in an interval with an infinite end, or None.

    This searches a doubling window like Mixed mode's, from `_REACH` to `_REACH_CAP`,
    within one `_Budget`. Finding nothing proves nothing, hence None rather than an
    empty tuple.
    """
    first, last = _number(low), _number(high)
    if first is None or last is None or not first < last:
        return None
    budget = _Budget()
    reach = _REACH
    while reach <= _REACH_CAP:
        if math.isinf(first) and math.isinf(last):
            window = (-reach, reach)
        elif math.isinf(last):
            window = (first, first + reach)
        else:
            window = (max(first, last - reach), last)
        start, end = (sp.Rational(bound) for bound in window)
        root = _bracketed(residual, variable, start, end, context, budget)
        if root is not None:
            return (_equated(variable, root, context),)
        reach *= 2
    return None


def _approximate(root: sp.Basic, context: Context) -> sp.Basic:
    """A root as the rational with its digits, like every approximate number, so it
    prints like one: `-1.16730` at six digits, truncated.
    """
    digits = context.precision_digits
    return simplest_rational(root.evalf(digits + GUARD), digits)


def _number(value: sp.Basic) -> float | None:
    """`value` as a real float, or None if it isn't real."""
    try:
        found = complex(sp.sympify(value).evalf())
    except Exception:
        return None
    if found.imag:
        return None
    return found.real


def _bracketed(
    residual: sp.Basic,
    variable: sp.Symbol,
    low: sp.Basic,
    high: sp.Basic,
    context: Context,
    budget: _Budget | None = None,
) -> sp.Basic | None:
    """One root of `residual` in `[low, high]`, found by scanning and bisection. The scan
    finds a piece whose ends straddle a single root. The evaluations are counted
    against `budget`, a search's, or else a budget of their own.
    """
    first, last = _number(low), _number(high)
    if first is None or last is None or not first < last:
        return None
    budget = budget or _Budget()
    return _scanned(
        residual, variable, first, last, context, budget, _RESCANS, _EDGE_RESCANS
    )


#: The most times one search may evaluate its residual, scanning and bisecting. A
#: residual undefined on many short intervals has every piece next to one scanned again,
#: and one with many poles has each bisected: `SQRT(SIN(x)) = 2`, which has no root,
#: would take minutes over all the windows.
_SEARCH_BUDGET = 5000


class _Budget:
    """The evaluations left to a search (see `_SEARCH_BUDGET`)."""

    def __init__(self) -> None:
        self.left = _SEARCH_BUDGET

    def spend(self) -> bool:
        """Whether one more evaluation is allowed, counting it."""
        self.left -= 1
        return self.left >= 0


def _scanned(
    residual: sp.Basic,
    variable: sp.Symbol,
    first: float,
    last: float,
    context: Context,
    budget: _Budget,
    depth: int,
    edges: int = 0,
) -> sp.Basic | None:
    """One root in `[first, last]` by a scan of `_SCAN` pieces, or None, also once
    `budget` runs out.

    The scan evaluates in floats, which only picks what to try: a sign change is
    bisected (`_bisect`), and a point where the value comes to 0 is evaluated again
    exactly (`_value_at`), a root only if that proves it zero. A point where the sign
    can't be told is passed over, the points beside it compared instead. The signs come
    from one evaluation of all the points in doubles (`_quick_signs`), and from sympy
    (`_scan_sign`) at a point whose sign that leaves in doubt.

    A point where the residual is undefined tells nothing about the sign beside it, so
    a root next to it is missed: `ATAN(z - 0.1/z) + ATAN(z + 0.1/z) = 0.5` is undefined
    at 0 and has its root at 0.28, short of the next point. Once the whole interval is
    scanned, a piece with one end undefined is scanned again, `depth` levels deep. A
    piece undefined at both ends is not, nor one whose sign change bisects to no root:
    rescanning every pole of `1/SIN(x)` makes the widening search far too slow.

    A piece at an end of the interval where the residual is undefined is scanned again
    up to `edges` levels deep: a single piece per level, the one next to the end.
    """
    digits = context.precision_digits + GUARD
    step = (last - first) / _SCAN
    # The pieces to scan again, and whether each is at an end of the interval.
    suspect: list[tuple[float, float, bool]] = []
    # The last point whose sign is known, and that sign.
    previous: tuple[float, int] | None = None
    # Whether the last point told was defined; a piece undefined at both ends, as
    # `LN(x)` is to the left of 0 over the reals, is not rescanned.
    defined = False
    start = first
    points = [first + index * step for index in range(_SCAN)] + [last]
    settled = _quick_signs(residual, variable, points)
    for index, point in enumerate(points):
        piece = (start, point, index in (1, _SCAN))
        start = point
        if not budget.spend():
            return None
        if index in settled:
            sign = settled[index]
        else:
            sign = _scan_sign(residual, variable, point)
        if sign == 0:
            exact = _value_at(residual, variable, point, digits)
            if exact is not None and exact.sign == 0:
                return _approximate(_exact(point), context)
            if exact is not None and exact.sign is None:
                continue
            sign = None if exact is None else exact.sign
        if sign is None:
            if defined:
                suspect.append(piece)
            previous, defined = None, False
            continue
        if index and not defined:
            suspect.append(piece)
        elif previous is not None and previous[1] != sign:
            found = _bisect(residual, variable, previous[0], point, context, budget)
            if found is not None:
                return found
        previous, defined = (point, sign), True
    for low, high, at_edge in suspect:
        if not (depth or (edges and at_edge)):
            continue
        found = _scanned(
            residual,
            variable,
            low,
            high,
            context,
            budget,
            max(depth - 1, 0),
            edges - 1 if at_edge and edges else 0,
        )
        if found is not None:
            return found
    return None


def _scan_sign(residual: sp.Basic, variable: sp.Symbol, point: float) -> int | None:
    """The sign of `residual` at `point` as evaluating it in floats gives it, 0 where
    that comes to zero, or None where it is undefined or not real.

    The sign is that of the sympy float, whose exponent has no limit: a value too small
    for a Python float keeps its sign.
    """
    evaluated = _substituted(residual, variable, point)
    if evaluated is None:
        return None
    try:
        real, imaginary = evaluated.evalf().as_real_imag()
    except Exception:
        return None
    if imaginary != 0 or not (real.is_Float or real.is_Rational):
        return None
    return 1 if real.is_positive else -1 if real.is_negative else 0


#: How much of its terms' size a value evaluated in doubles must keep for its sign to
#: be trusted: below it, cancellation may have taken every correct digit.
_CANCELLATION = 1e-10

#: The smallest value evaluated in doubles whose sign is trusted, far from underflow,
#: where a value is 0 that sympy, its exponent unlimited, gives a sign.
_UNDERFLOW = 1e-250

#: How small the imaginary part of a value evaluated in complex doubles must be,
#: relative to its real part, to be rounding, and how large to make the value non-real.
#: Between the two, the value is left to sympy.
_ROUNDING = 1e-12
_IMAGINARY = 1e-6


def _quick_signs(
    residual: sp.Basic, variable: sp.Symbol, points: Sequence[float]
) -> dict[int, int | None]:
    """The signs of `residual` at `points` by one evaluation in doubles, as
    `_scan_sign` gives them, by the index of the point, for the points where doubles
    settle the sign.

    The residual is evaluated in complex doubles, as a plot is (see
    `engine.vectorized`), or in real ones where that fails, as a comparison does.
    A sign is settled where the value is finite, clearly real or clearly not, and
    clearly not 0: its size is past underflow and keeps `_CANCELLATION` of the sum of
    its terms' sizes, as cancellation in doubles can make the sign wrong. No point is
    settled where the residual can't be evaluated this way, as one with a head that
    numpy and scipy have no code for, so the scan is then sympy's alone.
    """
    terms = _scan_terms(residual, variable)
    if terms is None:
        return {}
    import numpy as np

    values = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            for kind in (np.complex128, np.float64):
                try:
                    found = terms(np.asarray(points, dtype=kind))
                    values = np.array(
                        [
                            np.broadcast_to(np.asarray(term, np.complex128), len(points))
                            for term in found
                        ]
                    )
                    break
                except Exception:
                    continue
            if values is None:
                return {}
            total = values.sum(axis=0)
            size, scale = np.abs(total), np.abs(values).sum(axis=0)
            trusted = np.isfinite(total) & np.isfinite(scale)
            trusted &= (size > _UNDERFLOW) & (size > _CANCELLATION * scale)
            real = trusted & (np.abs(total.imag) <= _ROUNDING * np.abs(total.real))
            imaginary = trusted & (np.abs(total.imag) > _IMAGINARY * np.abs(total.real))
    settled: dict[int, int | None] = {
        int(index): 1 if total.real[index] > 0 else -1 for index in np.nonzero(real)[0]
    }
    settled.update((int(index), None) for index in np.nonzero(imaginary)[0])
    return settled


@functools.lru_cache(maxsize=16)
def _scan_terms(residual: sp.Basic, variable: sp.Symbol) -> Callable | None:
    """The terms of `residual`, a sum or else one term, compiled together as one
    function of `variable` over arrays, or None where that fails.

    It is kept for the rescans and windows of a search, which scan the same residual.
    """
    from rederive.engine.vectorized import lambdified

    terms = residual.args if isinstance(residual, sp.Add) else (residual,)
    try:
        return lambdified([variable], list(terms))
    except Exception:
        return None


def _at_point(residual: sp.Basic, variable: sp.Symbol, point: sp.Number) -> sp.Basic:
    """Substitute at a sample point. A scan or bisection evaluates the same
    expression at many points, so check once whether simple replacement suffices."""
    if type(variable) in SYMBOL_TYPES and replaceable(residual):
        return residual.xreplace({variable: point})
    return residual.subs(variable, point)


def _substituted(
    residual: sp.Basic, variable: sp.Symbol, point: float
) -> sp.Basic | None:
    """`residual` with `point` substituted as a float, or None where that fails, as
    `GAMMA` does at a pole: the residual is undefined there."""
    try:
        return _at_point(residual, variable, sp.Float(point))
    except Exception:
        return None


def _bisect(
    residual: sp.Basic,
    variable: sp.Symbol,
    low: float,
    high: float,
    context: Context,
    budget: _Budget | None = None,
) -> sp.Basic | None:
    """The root of `residual` between `low` and `high`, where its sign changes, or None
    if it changes sign without vanishing there, as at a pole or a jump.

    The residual is evaluated at exact points (`_value_at`), so its signs are right
    however much its terms cancel: `PHI^n/SQRT(5) - 10^100` is zero at its root to a
    hundred digits less than its terms. `_root_between` narrows the bracket and judges
    what it holds. Each evaluation is counted against `budget` if there is one.
    """
    digits = context.precision_digits + GUARD

    def value(point) -> _Value | None:
        if budget is not None and not budget.spend():
            return None
        return _value_at(residual, variable, point, digits)

    root = _root_between(value, low, high, digits)
    return None if root is None else _approximate(_exact(root), context)


#: How far, as a power of 2, the bracket of `_root_between` narrows between two brackets
#: whose values it compares, and the least power of that narrowing by which a root's
#: values shrink: a simple root's shrink by all of it, and over a narrowing of 65536
#: they must shrink by 16 at least.
_NARROWING = 16
_ORDER = mpmath.mpf(1) / 4

#: How far, as a power of 2, the bracket of `_root_between` narrows before a value
#: larger than at the wider bracket marks a pole.
_POLE_NARROWING = 10

#: The most points `_root_between` evaluates, enough to narrow a bracket of 1 to every
#: digit of a root near 10^-300 by halving alone.
_NARROWING_STEPS = 1200


def _root_between(
    value: Callable[[mpmath.mpf], _Value | None], low, high, digits: int
) -> mpmath.mpf | None:
    """The root between `low` and `high` of the residual that `value` evaluates, to
    `digits` digits, or None if the bracket holds none it can show.

    The residual must have opposite signs at the ends, or be proved zero at one. The
    bracket is narrowed by the secant method, as the Illinois variant keeps both ends
    moving, with a halving wherever that is slow, until it is `digits` digits of the
    root wide and `_NARROWING` halvings narrower than it was. A bracket holding 0 is cut
    there first, so that a root at 0 or next to it has its digits too. A point where
    the residual is undefined ends the search; one where its sign can't be told is
    stepped around (`_stepped_around`).

    What the bracket holds is judged by how the larger of the values at its ends
    changes as it narrows: at a root it shrinks with the bracket, at a pole it grows,
    and at a jump, as of `FLOOR(x) - 1/2` at 1, it comes to a side of the jump and
    stays. The search gives up where the value is larger than `_POLE_NARROWING`
    halvings before, or has not shrunk by the power `_ORDER` of the narrowing over
    three times `_NARROWING`, and takes the root only if it shrank by that power over
    the last `_NARROWING`. No size of a value could tell these apart: a jump can be
    small, and a root's residual large next to its digits.
    """
    with mpmath.workprec(int((digits + 10) * 3.33) + 10):
        a, b = mpmath.mpf(low), mpmath.mpf(high)
        if not a < b:
            return None
        fa, fb = value(a), value(b)
        if fa is None or fb is None:
            return None
        if fa.sign == 0:
            return a
        if fb.sign == 0:
            return b
        if fa.sign is None or fb.sign is None or fa.sign == fb.sign:
            return None
        if a < 0 < b:
            zero = mpmath.mpf(0)
            middle = value(zero)
            if middle is not None and middle.sign == 0:
                return zero
            if middle is not None and middle.sign == fa.sign:
                a, fa = zero, middle
            elif middle is not None and middle.sign == fb.sign:
                b, fb = zero, middle
        # The width of the bracket and the larger value at its ends, step by step.
        history = [(b - a, max(fa.size, fb.size))]
        tolerance = mpmath.mpf(2) ** -int(digits * 3.33)
        enough = history[0][0] * mpmath.mpf(2) ** -_NARROWING
        # The secant's weights on the values at the ends: an end kept twice running
        # has the other's halved, so that it moves too.
        weights = [mpmath.mpf(1), mpmath.mpf(1)]
        kept = None
        for _ in range(_NARROWING_STEPS):
            width = b - a
            if width <= enough and width <= tolerance * _magnitude(a, b):
                break
            middle = (a + b) / 2
            # Halved where the last two steps didn't halve the bracket.
            if len(history) < 3 or width <= history[-3][0] / 2:
                left, right = fa.size * weights[0], fb.size * weights[1]
                if left + right > 0:
                    middle = a + width * left / (left + right)
            if not a < middle < b:
                middle = (a + b) / 2
                if not a < middle < b:
                    break
            here = value(middle)
            if here is None:
                return None
            if here.sign == 0:
                return middle
            if here.sign is None:
                stepped = _stepped_around(value, (a, fa), (b, fb), middle)
                if stepped is None or isinstance(stepped, mpmath.mpf):
                    return stepped
                (a, fa), (b, fb) = stepped
                weights, kept = [mpmath.mpf(1), mpmath.mpf(1)], None
            elif here.sign == fa.sign:
                a, fa = middle, here
                weights = [mpmath.mpf(1), weights[1] / 2 if kept == 1 else weights[1]]
                kept = 1
            else:
                b, fb = middle, here
                weights = [weights[0] / 2 if kept == 0 else weights[0], mpmath.mpf(1)]
                kept = 0
            width, size = b - a, max(fa.size, fb.size)
            # A pole, and a jump: neither can be narrowed to a root.
            wider = _wider(history, width, _POLE_NARROWING)
            if wider is not None and size > wider[1]:
                return None
            wider = _wider(history, width, 3 * _NARROWING)
            if wider is not None and size > wider[1] * (width / wider[0]) ** _ORDER:
                return None
            history.append((width, size))
        else:
            return None
        width, size = b - a, max(fa.size, fb.size)
        wider = _wider(history, width, _NARROWING) or history[0]
        if size > wider[1] * (width / wider[0]) ** _ORDER:
            return None
        return a + (b - a) * fa.size / (fa.size + fb.size)


def _magnitude(low: mpmath.mpf, high: mpmath.mpf) -> mpmath.mpf:
    """The least magnitude in `[low, high]`, the scale of a root there."""
    if low <= 0 <= high:
        return mpmath.mpf(0)
    return min(abs(low), abs(high))


def _wider(
    history: list[tuple[mpmath.mpf, mpmath.mpf]], width: mpmath.mpf, halvings: int
) -> tuple[mpmath.mpf, mpmath.mpf] | None:
    """The last bracket of `history` at least `halvings` halvings wider than `width`."""
    for entry in reversed(history):
        if entry[0] >= width * 2**halvings:
            return entry
    return None


def _stepped_around(
    value: Callable[[mpmath.mpf], _Value | None],
    low: tuple[mpmath.mpf, _Value],
    high: tuple[mpmath.mpf, _Value],
    middle: mpmath.mpf,
):
    """The bracket `[low, high]` narrowed around `middle`, a point where the residual's
    sign can't be told, by its values a little to either side: a root there if one is
    proved zero, None if a sign there can't be told either."""
    offset = (high[0] - low[0]) * mpmath.mpf(2) ** -20
    beside = []
    for point in (middle - offset, middle + offset):
        here = value(point)
        if here is None or here.sign is None:
            return None
        if here.sign == 0:
            return point
        beside.append((point, here))
    left, right = beside
    if left[1].sign != right[1].sign:
        return left, right
    if left[1].sign == low[1].sign:
        return right, high
    return low, left


@dataclass(frozen=True)
class _Value:
    """The residual's value at a point as far as its sign is known: `sign` is 1 or -1,
    0 where the value is proved zero, or None where it is too small for its sign to be
    told; `size` is its absolute value."""

    sign: int | None
    size: mpmath.mpf


#: A value whose sign can't be told.
_UNSIGNED = _Value(None, mpmath.mpf(0))

#: The largest denominator of a rational exponent with which `_value_at` takes a power of
#: a rational exactly, so that a root such as `x = 1/4` of `x^x = SQRT(2)/2` is proved.
_EXACT_ROOT = 100


# SymPy issue, still in 1.15.0rc3: `Integer(135)**Rational(3*2**88 + 1, 2**90)` never
# ends. `Integer._eval_power` multiplies the prime factors of the base back together,
# each to its multiplicity times the exponent's numerator, reduced by the denominator;
# where the multiplicities differ, as in `135 = 3^3*5`, that can be a number of about as
# many bits as the denominator is large.
class _HeldPower(sp.Function):
    """A power that is not taken exactly where that could build a huge number: one of a
    rational to a rational exponent with a denominator over `_EXACT_ROOT`. It has a value
    to any precision, and any other power of numbers is the ordinary one."""

    nargs = 2

    @classmethod
    def eval(cls, base, exponent):
        if not (base.is_number and exponent.is_number):
            return None
        if (
            not (base.is_Rational and exponent.is_Rational)
            or exponent.q <= _EXACT_ROOT
            or base in (0, 1, -1)
        ):
            return base**exponent
        if base < 0:
            return sp.S.NegativeOne**exponent * cls(-base, exponent)
        return None

    def _eval_is_extended_positive(self):
        return True if self.is_number else None

    def _eval_is_finite(self):
        return True if self.is_number else None

    def _eval_evalf(self, prec):
        digits = mpmath.libmp.prec_to_dps(prec) + 5
        return sp.Pow(*self.args, evaluate=False).evalf(digits)


@functools.lru_cache(maxsize=16)
def _powers_held(residual: sp.Basic, variable: sp.Symbol) -> sp.Basic:
    """`residual` with each power that a rational `variable` can make one of a rational to
    a long fraction as a `_HeldPower`: one with `variable` in its exponent, or with a long
    fraction there already."""

    def long(power: sp.Basic) -> bool:
        if not isinstance(power, sp.Pow) or power.free_symbols != {variable}:
            return False
        exponent = power.exp
        return exponent.has(variable) or (
            bool(exponent.is_Rational) and exponent.q > _EXACT_ROOT
        )

    return residual.replace(long, lambda power: _HeldPower(*power.args))


def _value_at(
    residual: sp.Basic, variable: sp.Symbol, point, digits: int
) -> _Value | None:
    """The value of `residual` at `point`, or None where it is undefined or not real.

    The point is substituted as the exact rational it is, so a conditional evaluated
    at it computes exactly, and the value is evaluated to `digits` correct digits,
    with the working precision that takes; a value that needs more than evaluation
    allows has no sign. It is proved zero only where substitution computes an exact 0:
    a residual with float coefficients computes in floats, and its 0 has no sign. A power
    with a long fraction for its exponent, as `x^x` has at most points, is only
    evaluated, not computed exactly (see `_HeldPower`).

    The digits are those of the larger part of a complex value, so an imaginary part
    smaller than the last digit of the real one is the rounding of logarithms of complex
    numbers that cancel, and the value is real.
    """
    try:
        exact = _at_point(_powers_held(residual, variable), variable, _exact(point))
        if exact == 0:
            return _Value(0, mpmath.mpf(0)) if exact is sp.S.Zero else _UNSIGNED
        real, imaginary = exact.evalf(digits, strict=True).as_real_imag()
    except sp.core.evalf.PrecisionExhausted:
        return _UNSIGNED
    except Exception:
        return None
    if not real.is_Float or abs(imaginary) > abs(real) * sp.Float(10) ** (1 - digits):
        return None
    if real == 0:
        return _UNSIGNED
    return _Value(1 if real > 0 else -1, abs(mpmath.mpf(real)))


def _exact(point) -> sp.Rational:
    """A float, sympy's or mpmath's or Python's, as the rational it is."""
    if isinstance(point, sp.Rational):
        return point
    if isinstance(point, float):
        return sp.Rational(point)
    # Read without rounding to the working precision, as `mpmath.mpf` would.
    sign, mantissa, exponent, _ = point._mpf_
    return (-1) ** sign * sp.Integer(mantissa) * sp.Integer(2) ** exponent


def _vanishing(residual: sp.Basic, variable: sp.Symbol, point, digits: int) -> bool:
    """Whether `residual` has a root at `point` to `digits - 2` digits: whether it is
    proved zero there, or `_root_between` finds a root in a bracket that wide around
    it."""

    def value(at) -> _Value | None:
        return _value_at(residual, variable, at, digits)

    with mpmath.workprec(int((digits + 10) * 3.33) + 10):
        try:
            center = mpmath.mpf(point)
        except Exception:
            return False
        here = value(center)
        if here is None:
            return False
        if here.sign == 0:
            return True
        offset = (abs(center) or mpmath.mpf(1)) * mpmath.mpf(10) ** (2 - digits)
        return _root_between(value, center - offset, center + offset, digits) is not None


def _searched(
    residual: sp.Basic, variable: sp.Symbol, context: Context, real: bool = True
) -> tuple[sp.Basic, ...] | None:
    """The last resort of Mixed and Approximate modes: every root of a polynomial with
    number coefficients (the real ones with `real`), and of anything else the first
    real root of `[-10, 10]`, doubling the interval until one turns up, as the manual
    describes for Mixed. The cap is ours, and so is the `_Budget` of the search.
    """
    polynomial = _number_polynomial(residual, variable)
    if polynomial is not None:
        roots = _polynomial_roots(polynomial, context, real)
        if not roots:
            return None
        return tuple(_equated(variable, root, context) for root in roots)
    budget = _Budget()
    reach = _REACH
    while reach <= _REACH_CAP:
        root = _bracketed(
            residual, variable, sp.Integer(-reach), sp.Integer(reach), context, budget
        )
        if root is not None:
            return (_equated(variable, root, context),)
        reach *= 2
    return None


#: The most interval enclosures one search may compute.
_EXPLORATION = 1000


@dataclass(frozen=True)
class _Search:
    """What `_explored` found: a root, or whether it proved that there is none."""

    root: sp.Basic | None
    rootless: bool


def _explored(
    residual: sp.Basic,
    variable: sp.Symbol,
    low: sp.Basic,
    high: sp.Basic,
    context: Context,
) -> _Search:
    """A root of `residual` in `[low, high]` found by interval arithmetic, or the finding
    that it has none there.

    The interval is cut in halves, leftmost first. A piece on which the enclosure of
    the residual's values excludes zero holds no root and is dropped; the sign of the
    residual is known at each cut, and a piece whose ends differ in sign is bisected.
    So two roots closer together than a scan's step, `SIN(x^2) = #e^x` near -6.86, are
    told apart once the pieces are narrow enough to put a cut between them. If every
    piece is dropped, there is no root; a piece that gets too narrow, a residual that
    has no enclosure, or running out of `_EXPLORATION` proves nothing. An infinite end
    is reached by pieces that double in length. The pieces cover the doubles from the
    one at or below `low` to the one at or above `high`, so the bounds themselves are
    covered whatever their value. A finding of no root is as sound as the enclosures of
    `_enclosing`, short of the reals strictly between an end of a piece whose sign is
    proved and the next double, which no enclosure looks at (see below).

    On the real branch an odd root of a negative value is real (`RealPower`),
    and the residual is enclosed, bisected and refined in that form.
    """
    principal = context.branch is not Branch.ANY
    if residual.has(RealPower):
        residual = residual.rewrite(RealPower, sp.Abs)
    enclose = _enclosing(residual, variable, principal)
    first, last = _outward(low, -math.inf), _outward(high, math.inf)
    if enclose is None or first is None or last is None:
        return _Search(None, False)
    budget = _EXPLORATION
    complete = True
    pieces = [
        (first, last, _sign_at(enclose, first), _sign_at(enclose, last))
    ]
    while pieces:
        low, high, below, above = pieces.pop()
        # An end proved no root is left out, so a jump there, as of `SIGN(z)` at 0,
        # doesn't keep the piece from being dropped.
        inner = (
            math.nextafter(low, math.inf) if below not in (0, None) else low,
            math.nextafter(high, -math.inf) if above not in (0, None) else high,
        )
        values = _enclosed(enclose, *inner) if inner[0] <= inner[1] else None
        budget -= 1
        if budget < 0:
            return _Search(None, False)
        if values is not None and _excludes_zero(values):
            continue
        if below in (1, -1) and above in (1, -1) and below != above:
            root = _bisect(residual, variable, low, high, context)
            if root is not None:
                return _Search(root, False)
        middle = _cut(low, high)
        if middle is None:
            complete = False
            continue
        sign = _sign_at(enclose, middle)
        if sign == 0:
            root = _polished(residual, variable, middle, low, high, context)
            if root is not None:
                return _Search(root, False)
        pieces.append((middle, high, sign, above))
        pieces.append((low, middle, below, sign))
    return _Search(None, complete)


def _outward(bound: sp.Basic, toward: float) -> float | None:
    """The double nearest `bound` on its side `toward` (minus or plus infinity) or at
    it, as SymPy decides the sign of their difference, or None if it can't."""
    if bound.is_infinite:
        return toward if (bound > 0) == (toward > 0) else -toward
    if bound.is_Float:
        bound = sp.Rational(bound)
    try:
        point = float(bound.evalf(20))
    except Exception:
        return None
    for _ in range(4):
        if math.isinf(point):
            return None
        difference = sp.Rational(point) - bound
        if (difference.is_nonpositive if toward < 0 else difference.is_nonnegative):
            return point
        point = math.nextafter(point, toward)
    return None


def _cut(low: float, high: float) -> float | None:
    """Where to cut `[low, high]` in two, or None if it is too narrow to cut. A piece
    with an infinite end is cut so that its finite part doubles."""
    if math.isinf(low) and math.isinf(high):
        return 0.0
    if math.isinf(high):
        return low + max(1.0, abs(low))
    if math.isinf(low):
        return high - max(1.0, abs(high))
    middle = (low + high) / 2
    if not low < middle < high or high - low <= 1e-13 * max(1.0, abs(middle)):
        return None
    return middle


def _sign_at(enclose: Callable, point: float) -> int | None:
    """The sign of the residual at `point` as its enclosure there proves it: 0 if the
    enclosure holds zero, 2 if the value is proved not real, None if there is none."""
    if math.isinf(point):
        return None
    values = _enclosed(enclose, point, point)
    if values is None:
        return None
    real, imaginary = values
    if imaginary is not None and not _holds_zero(imaginary):
        return 2
    if real.a > 0:
        return 1
    if real.b < 0:
        return -1
    return 0


def _polished(
    residual: sp.Basic,
    variable: sp.Symbol,
    point: float,
    low: float,
    high: float,
    context: Context,
) -> sp.Basic | None:
    """The root near `point`, where the residual's enclosure holds zero, refined by
    Newton's method, or None if that leaves `[low, high]` or finds no root."""
    digits = context.precision_digits + GUARD
    try:
        found = sp.nsolve(residual, variable, point, prec=digits, verify=False)
    except Exception:
        return None
    value = _number(found)
    if value is None or not low <= value <= high:
        return None
    if not _vanishing(residual, variable, found, digits):
        return None
    return _approximate(found, context)


def _excludes_zero(values) -> bool:
    """Whether an enclosure `(real, imaginary)` proves the value nonzero."""
    real, imaginary = values
    return not _holds_zero(real) or (imaginary is not None and not _holds_zero(imaginary))


def _holds_zero(interval) -> bool:
    return not (interval.a > 0 or interval.b < 0)


def _enclosed(enclose: Callable, low: float, high: float):
    """The enclosure of the residual's values over `[low, high]` as a pair of intervals,
    its real part and its imaginary part (None for a real value), or None if the
    residual is undefined somewhere in it or the arithmetic fails."""
    try:
        real, imaginary = enclose(mpmath.iv.mpf([low, high]))
    except Exception:
        return None
    for part in (real, imaginary):
        if part is None:
            continue
        if not isinstance(part, mpmath.ctx_iv.ivmpf):
            return None
        if mpmath.isnan(part.a) or mpmath.isnan(part.b):
            return None
    return real, imaginary


class _NoEnclosure(Exception):
    """A residual with a part interval arithmetic has no rule for."""


def _enclosing(
    residual: sp.Basic, variable: sp.Symbol, principal: bool
) -> Callable | None:
    """A function from an interval of `variable` to an enclosure of every value of
    `residual` on it, its real and imaginary parts, or None if a part of it has no
    such rule.

    The rules are those of `mpmath.iv`, which rounds outwards, and a constant is
    enclosed by bounds that hold it (`_constant_enclosure`). A power of a negative base
    is complex on the principal branch, `x^(1/3)` being `ABS(x)^(1/3)*#e^(#i*pi/3)`
    there, so `x^(2/3) - 2*x^(1/3) = 35` is proved to have no root below 0 by its
    imaginary part. Off it (`principal` false) a fractional power of a base that may be
    negative has no rule. A function of a complex value, a fractional power of a base
    whose values have both signs, `LN` of one not positive and a constant the bounds
    don't cover have no rule either; they raise, and the piece they are on is then not
    dropped.
    """
    try:
        return _enclosure(residual, variable, principal)
    except Exception:
        return None


def _enclosure(expression: sp.Basic, variable: sp.Symbol, principal: bool) -> Callable:
    iv = mpmath.iv
    if not expression.has(variable):
        constant = _constant_enclosure(expression)
        return lambda box: constant
    if expression == variable:
        return lambda box: (box, None)
    if isinstance(expression, (sp.Add, sp.Mul)):
        parts = [_enclosure(part, variable, principal) for part in expression.args]
        operation = _sum if isinstance(expression, sp.Add) else _product

        def combined(box):
            total = parts[0](box)
            for part in parts[1:]:
                total = operation(total, part(box))
            return total

        return combined
    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        lower = _enclosure(base, variable, principal)
        if exponent.is_Integer:
            power = int(exponent)
            return lambda box: _integer_power(lower(box), power)
        if exponent.is_Rational:
            turn = _constant_enclosure(exponent)[0] * iv.pi if principal else None
            return lambda box: _rational_power(_real(lower(box)), exponent, turn)
        upper = _enclosure(exponent, variable, principal)
        return lambda box: (_real_power(_real(lower(box)), _real(upper(box))), None)
    if isinstance(expression, sp.Abs):
        inner = _enclosure(expression.args[0], variable, principal)
        return lambda box: (_absolute(inner(box)), None)
    if isinstance(expression, sp.sign):
        inner = _enclosure(expression.args[0], variable, principal)
        return lambda box: (_signs(_real(inner(box))), None)
    calls = {
        sp.exp: iv.exp,
        sp.sin: iv.sin,
        sp.cos: iv.cos,
        sp.tan: iv.tan,
        sp.atan: lambda values: iv.atan2(values, iv.mpf(1)),
        sp.log: _logarithm,
    }
    call = calls.get(type(expression))
    if call is None or len(expression.args) != 1:
        raise _NoEnclosure(type(expression).__name__)
    inner = _enclosure(expression.args[0], variable, principal)
    return lambda box: (call(_real(inner(box))), None)


def _constant_enclosure(constant: sp.Basic):
    """An enclosure of a constant, real or complex: bounds that hold it however its
    digits cancel (see `enclosure.bounds`), as `mpmath.iv` intervals."""
    found = bounds(sp.sympify(constant))
    if found is None:
        raise _NoEnclosure("not a number")
    real, imaginary = found
    return _interval(real), None if imaginary is None else _interval(imaginary)


def _interval(ends):
    """The `mpmath.iv` interval between two binary fractions, which it keeps exact."""
    low, high = ends
    return mpmath.iv.mpf([mpmath.mp.make_mpf(low), mpmath.mp.make_mpf(high)])


def _real(values):
    """The real interval of an enclosure that is real."""
    real, imaginary = values
    if imaginary is not None:
        raise ValueError("a function of a complex value")
    return real


def _sum(left, right):
    (a, b), (c, d) = left, right
    imaginary = b if d is None else d if b is None else b + d
    return a + c, imaginary


def _product(left, right):
    (a, b), (c, d) = left, right
    if b is None and d is None:
        return a * c, None
    if b is None:
        return a * c, a * d
    if d is None:
        return a * c, b * c
    return a * c - b * d, a * d + b * c


def _integer_power(values, power: int):
    real, imaginary = values
    if imaginary is None:
        return real**power, None
    if power < 0:
        size = real**2 + imaginary**2
        values = (real / size, -imaginary / size)
        power = -power
    result = (mpmath.iv.mpf(1), None)
    for _ in range(power):
        result = _product(result, values)
    return result


def _rational_power(base, exponent: sp.Rational, turn):
    """`base^exponent` for a real base of one sign: on the principal branch the turn of
    a negative base is `exponent*pi`; with no `turn`, off it, a base that may be
    negative has no rule."""
    iv = mpmath.iv
    if base.a >= 0:
        return _real_power(base, iv.mpf(int(exponent.p)) / iv.mpf(int(exponent.q))), None
    if base.b > 0 or turn is None:
        raise ValueError("a power of a value that may be negative")
    size = _real_power(-base, iv.mpf(int(exponent.p)) / iv.mpf(int(exponent.q)))
    return size * iv.cos(turn), size * iv.sin(turn)


def _real_power(base, exponent):
    """`base^exponent` over intervals, for a base whose values are nonnegative."""
    iv = mpmath.iv
    if base.a > 0:
        return iv.exp(exponent * iv.log(base))
    if base.a == 0 and exponent.a > 0:
        top = iv.exp(exponent * iv.log(iv.mpf(base.b))) if base.b > 0 else iv.mpf(0)
        return iv.mpf([0, top.b])
    raise ValueError("a power of a value that may be negative")


def _signs(values):
    """The signs of the values in an interval."""
    low = 1 if values.a > 0 else 0 if values.a == 0 else -1
    high = -1 if values.b < 0 else 0 if values.b == 0 else 1
    return mpmath.iv.mpf([low, high])


def _logarithm(argument):
    if argument.a > 0:
        return mpmath.iv.log(argument)
    raise ValueError("a logarithm of a value that may not be positive")


def _absolute(values):
    real, imaginary = values
    if imaginary is not None:
        return mpmath.iv.sqrt(real**2 + imaginary**2)
    if real.a >= 0:
        return real
    if real.b <= 0:
        return -real
    return mpmath.iv.mpf([0, max(-real.a, real.b)])


# -- solutions over the reals ------------------------------------------------------


def _real_where(
    entries: tuple[sp.Basic, ...],
    names: Sequence[str],
    context: Context,
    expression: sp.Basic,
    divisors: Sequence[sp.Basic],
) -> tuple[sp.Basic, ...]:
    """The entries of a solve of `expression` over the reals, with each solution that
    is real for some values of the parameters only written under the condition that it
    is: `x^2 = a`
    gives `x = IF(a >= 0, -SQRT(a))` and `x = IF(a >= 0, SQRT(a))`, `SIN(x) = a` its two
    families under `-1 <= a <= 1`, and `#e^x = a` the solution `IF(a > 0, LN(a))`.

    The condition is exact: it holds for precisely the values of the parameters, each
    in its declared domain, at which the solution is real (see `_reality`). A solution
    real at every such value stays as it is, and one real at none is dropped. Where the
    exact condition can't be stated, as for a parameter not declared real, the
    solution stays as it is too. The solution of a system is real where all its values
    are, and each value is written under that condition; a solution already under a
    condition is written under both. A solution that is real at isolated values of a
    parameter only, where another solution has the same value, is left in that one
    (see `_points_merged`): of the cube roots of `a`, only `a^(1/3)` and the one that
    is `-(-a)^(1/3)` for a negative `a` are ever real, and the third only at 0.

    Derive 6.1 writes no condition: `SOLVE(x^2 = a, x, Real)` is `x = -SQRT(a) OR x =
    SQRT(a)`, though for a negative `a` neither is a real solution, and `SOLVE(#e^x =
    a, x, Real)` is `x = LN(a)`. Rederive states the condition, as the TI-Nspire does,
    in the form Derive itself gives a solution that holds under a condition on the
    parameters: Derive 6.1 answers `SOLVE(SQRT(x) = a, x)` with `x = IF(a > 0, a^2)`.
    This departure is the maintainer's decision, made after reviewing Derive's answer;
    don't change it to follow Derive without asking.
    """
    samples = Converter(context).samples

    def defined(zero: dict[sp.Symbol, sp.Basic]) -> bool | None:
        return _defined_with(expression, divisors, zero, samples)

    written: list[sp.Basic] = []
    for entry in entries:
        try:
            found = _entry_over_reals(entry, names, context, defined)
        except Exception:
            found = entry
        if found is not None:
            written.append(found)
    places = [
        index
        for index, entry in enumerate(written)
        if isinstance(entry, sp.Equality) and _solves(entry, names)
    ]
    variables = {written[index].lhs for index in places}
    if len(variables) != 1 or not any(
        _isolated_points(written[index].rhs) for index in places
    ):
        return tuple(written)
    (variable,) = variables
    values = _points_merged([written[index].rhs for index in places])
    merged = [_equated(variable, value, context) for value in values]
    rest = [entry for index, entry in enumerate(written) if index not in places]
    rest[places[0] : places[0]] = merged
    return tuple(rest)


def _solves(relation: sp.Basic, names: Sequence[str]) -> bool:
    """Whether `relation` is a solution `x = value` for one of the variables `names`."""
    return (
        isinstance(relation, sp.Equality)
        and isinstance(relation.lhs, sp.Symbol)
        and relation.lhs.name in names
        and not any(
            getattr(symbol, "name", None) in names
            for symbol in relation.rhs.free_symbols
        )
    )


def _entry_over_reals(
    entry: sp.Basic, names: Sequence[str], context: Context, defined: _Defined
) -> sp.Basic | None:
    """`entry` under the condition that it is a real solution, as `_real_where` writes
    it, or None where it is real for no value of the parameters."""
    if isinstance(entry, Vector):
        relations = list(entry.args[: len(names)])
        rest = list(entry.args[len(names) :])
    else:
        relations, rest = [entry], []
    if not all(_solves(relation, names) for relation in relations):
        return entry
    parts = []
    conditions = []
    for relation in relations:
        value, given = relation.rhs, sp.true
        if isinstance(value, sp.Piecewise):
            if len(value.args) != 1:
                return entry
            ((value, given),) = value.args
        if all(_is_integer_index(symbol) for symbol in value.free_symbols):
            # A number, decided real or not where the solutions were found.
            parts.append((relation, value, given, value))
            continue
        found = _reality(value, defined) or _reality_by_pieces(value)
        if found is None:
            return entry
        condition, rewritten = found
        conditions.append(condition)
        parts.append((relation, value, given, rewritten))
    values = [value for _, value, _, _ in parts]
    condition = _condition_stated(sp.And(*conditions), context, values)
    if condition is None or condition is sp.true:
        return entry
    if condition is sp.false:
        return None
    relations = []
    for relation, value, given, rewritten in parts:
        both = _condition_stated(sp.And(given, condition), context)
        if both is None:
            both = sp.And(given, condition)
        if both is sp.false:
            return None
        if rewritten != value:
            value = _value_written(rewritten, context)
        guarded = value if both is sp.true else sp.Piecewise((value, both))
        relations.append(_equated(relation.lhs, guarded, context))
    if isinstance(entry, Vector):
        return Vector(*relations, *rest)
    (relation,) = relations
    return relation


#: The inverse functions that are real only where their argument is real, each with
#: the real arguments at which it is real. Each `g` has a function `f` real on the
#: reals with `f(g(w)) = w`, as SIN for ASIN and `#e^w` for LN, so a real `g(w)` makes
#: `w` real.
_REAL_PREIMAGES: dict[type, Callable[[sp.Basic], sp.Basic]] = {
    sp.log: lambda w: sp.Gt(w, 0),
    sp.asin: lambda w: sp.And(sp.Le(-1, w), sp.Le(w, 1)),
    sp.acos: lambda w: sp.And(sp.Le(-1, w), sp.Le(w, 1)),
    sp.atan: lambda w: sp.true,
    sp.acot: lambda w: sp.true,
    sp.asec: lambda w: sp.Or(sp.Le(w, -1), sp.Ge(w, 1)),
    sp.acsc: lambda w: sp.Or(sp.Le(w, -1), sp.Ge(w, 1)),
    sp.asinh: lambda w: sp.true,
    sp.acosh: lambda w: sp.Ge(w, 1),
    sp.atanh: lambda w: sp.And(sp.Lt(-1, w), sp.Lt(w, 1)),
    sp.acoth: lambda w: sp.Or(sp.Lt(w, -1), sp.Gt(w, 1)),
}


#: Whether the equation being solved is defined, for some value of its variable, where
#: the parameters take the values a substitution gives them: True if it is, False if
#: it is undefined for every value, None if undecided (see `_defined_with`). A
#: parameter given None stands for every value it may take.
_Defined = Callable[[dict[sp.Symbol, sp.Basic | None]], bool | None]


def _reality(value: sp.Basic, defined: _Defined) -> tuple[sp.Basic, sp.Basic] | None:
    """The condition on the real parameters of `value` under which it is real, and
    `value` written as it is there, or None where the exact condition isn't found.
    `defined` says where the equation `value` solves is defined.

    The condition is exact, both necessary and sufficient, because it is read off
    the structure of `value` where the structure decides it: a sum with one term that
    may not be real is real where that term is, and so is a product with one such
    factor, the others real, or where the real factors vanish and the equation is
    defined (see `_vanishing_where_defined`): `SQRT(a)*b` solves `x^2 = a*b^2` at `b =
    0` for every `a`, while `SQRT(a)*k` solves `x/k = SQRT(a)` at no `k = 0`. A root
    `w^(1/n)` is real exactly where `w` is real and not negative, since its `n`th power
    is `w`, and the principal root of a negative number is not real; `LN(w)`, `ASIN(w)`
    and the other inverse functions in `_REAL_PREIMAGES` are real exactly where `w` is
    real and in the range of the function they invert, and so is Lambert W on the
    branches 0 and -1 (see `_lambert_reality`). A complex number times a root of a real
    `w` is real where the root's argument, 0 for a positive `w` and `pi/n` for a
    negative one, turns the number onto the real axis, or where `w` is 0, and it is
    written as a real root there: `-(1 - SQRT(3)*#i)*a^(1/3)/2` is `-(-a)^(1/3)` where
    `a <= 0`. `#e^(p + #i*q)` is real where `SIN(q) = 0` (see `_exponential_reality`),
    and COS or COSH of `w` everywhere `w^2` is real, as `COS(SQRT(a))` is. Anything
    else, as two terms that may not be real (`SQRT(a) - SQRT(b)` is real where `a = b <
    0`) or another function of a value that may not be real, is not decided.
    """
    if value.is_extended_real is True:
        return sp.true, value
    if any(symbol.is_extended_real is not True for symbol in value.free_symbols):
        return None
    try:
        if isinstance(value, sp.Add):
            unknown = [
                term for term in value.args if not _real_wherever(term, defined)
            ]
            if not unknown:
                return sp.true, value
            # A common phase belongs to the whole coefficient.
            # In particular the real and imaginary parts of a root
            # multiplier can occupy distinct rational rows.
            if len(unknown) > 1:
                factors, rest = common_factors(value, lambda _: True)
                if not factors:
                    return None
                product = sp.Mul(*factors, rest)
                return _product_reality(product, defined) if product.is_Mul else None
            (term,) = unknown
            found = _reality(term, defined)
            if found is None:
                return None
            condition, rewritten = found
            return condition, value - term + rewritten
        if isinstance(value, sp.Mul):
            return _product_reality(value, defined)
        if isinstance(value, sp.Pow):
            return _power_reality(value, defined)
        preimage = _REAL_PREIMAGES.get(type(value))
        if preimage is not None and len(value.args) == 1:
            found = _reality(value.args[0], defined)
            if found is None:
                return None
            condition, argument = found
            return sp.And(condition, preimage(argument)), value.func(argument)
        if isinstance(value, sp.LambertW):
            return _lambert_reality(value, defined)
        if isinstance(value, sp.exp):
            return _exponential_reality(value)
        if isinstance(value, (sp.cos, sp.cosh)):
            # An even function, real on the reals, of `w` is one of `w^2`, so it is real
            # where `w^2` is; that is the exact condition only where it always holds.
            found = _reality(sp.expand(value.args[0] ** 2), defined)
            return (sp.true, value) if found and found[0] is sp.true else None
    except Exception:
        return None
    return None


def _reality_by_pieces(value: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for a value in one real parameter whose structure doesn't decide it:
    the values of the parameter at which its imaginary part is 0, found on each side of
    where its radicand changes sign (see `_over_pieces`), or None. `#i*(a^(1/3) + 1)`
    is real for no `a`, the real part of `a^(1/3) + 1` being positive for every `a`."""
    parameters = value.free_symbols
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    if parameter.is_extended_real is not True:
        return None

    def real(
        parts: list[tuple[sp.Basic, sp.Basic]], local: sp.Symbol, domain: sp.Set
    ) -> sp.Set | None:
        ((_, up),) = parts
        return _solved_within(sp.Eq(up, 0), local, domain)

    holds = _over_pieces([value], parameter, real)
    if holds is None:
        return None
    if holds is sp.S.EmptySet:
        return sp.false, value
    if holds == sp.S.Reals:
        return sp.true, value
    return holds.as_relational(parameter), value


def _exponential_reality(value: sp.exp) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for `#e^w`, with `w` written out as `p + #i*q`: `#e^p*(COS(q) +
    #i*SIN(q))` is real where `SIN(q) = 0`, and is `#e^p*COS(q)` there."""
    real, imaginary = sp.expand_complex(value.args[0]).as_real_imag()
    if any(part.has(sp.re, sp.im, sp.arg, sp.atan2) for part in (real, imaginary)):
        return None
    if real.is_extended_real is not True or imaginary.is_extended_real is not True:
        return None
    return sp.Eq(sp.sin(imaginary), 0), sp.exp(real) * sp.cos(imaginary)


def _lambert_reality(
    value: sp.LambertW, defined: _Defined
) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for Lambert W on the branch 0 or -1. A real value `t` of W at `w` makes
    `w = t*#e^t` real, and at a real `w` it is real on branch 0 exactly where `w >=
    -#e^(-1)`, and on branch -1 where `-#e^(-1) <= w < 0`."""
    branch = value.args[1] if len(value.args) == 2 else sp.S.Zero
    if branch not in (sp.S.Zero, sp.S.NegativeOne):
        return None
    found = _reality(value.args[0], defined)
    if found is None:
        return None
    condition, argument = found
    above = sp.Ge(argument, -sp.exp(-1))
    if branch == 0:
        return sp.And(condition, above), sp.LambertW(argument)
    return sp.And(condition, above, sp.Lt(argument, 0)), sp.LambertW(argument, -1)


def _real_wherever(value: sp.Basic, defined: _Defined) -> bool:
    """Whether `value` is real wherever it is defined, as `1/a` is."""
    if value.is_extended_real is True:
        return True
    if not value.free_symbols:
        return False
    found = _reality(value, defined)
    return found is not None and found[0] is sp.true


def _nonzero_wherever(value: sp.Basic) -> bool:
    """Whether `value` is nonzero wherever it is defined: a product of factors proved
    nonzero and of reciprocals, as `2*pi/k` is."""
    if value.is_zero is False:
        return True
    return all(
        factor.is_zero is False
        or (isinstance(factor, sp.Pow) and factor.exp.is_negative is True)
        for factor in sp.Mul.make_args(value)
    )


def _vanishing_where_defined(value: sp.Basic, defined: _Defined) -> sp.Basic | None:
    """The condition on the parameters under which `value`, in them alone, is 0 and
    the equation is defined, `false` where there are no such values, or None where
    that isn't decided: the zeros of each factor of its numerator are listed exactly,
    and the equation must be defined at all of a factor's zeros or at none of them.
    `k` vanishes at `k = 0`, where `x/k = 1` is undefined, so the condition for it is
    `false`. A factor whose zeros can't be listed vanishes where it is 0, a root where
    its base is, if the equation is defined for every value of its parameters:
    `SQRT(MOD(a, 2))` where `MOD(a, 2) = 0`."""
    if _nonzero_wherever(value):
        return sp.false
    try:
        numerator = sp.fraction(sp.together(value))[0]
        factors = sp.factor_list(numerator)[1]
    except Exception:
        return None
    alternatives = []
    for factor, _ in factors:
        if not factor.free_symbols:
            continue
        zeros = _real_zeros(factor)
        if zeros is None:
            # Zeros that aren't listed, as those of `MOD(a, 2)` at every even `a`, are
            # stated as they are where the equation is defined at all of them.
            if defined(dict.fromkeys(factor.free_symbols)) is not True:
                return None
            while isinstance(factor, sp.Pow) and factor.exp.is_positive:
                factor = factor.base
            alternatives.append(sp.Eq(factor, 0))
            continue
        found = {defined(zero) for zero in zeros}
        if found <= {False}:
            continue
        if found != {True}:
            return None
        alternatives.append(sp.Eq(factor, 0))
    return sp.Or(*alternatives)


#: The functions defined at every complex argument, as are sums, products and powers
#: with a nonnegative exponent.
_DEFINED_EVERYWHERE = (
    sp.exp,
    sp.sin,
    sp.cos,
    sp.sinh,
    sp.cosh,
    sp.Abs,
    sp.floor,
    sp.ceiling,
)


def _defined_throughout(
    expression: sp.Basic, divisors: Sequence[sp.Basic], names: set[str]
) -> bool:
    """Whether the equation `expression`, divided by `divisors` as written, is defined
    at every value of the parameters `names`: no divisor has one of them, and each part
    of the equation that has one is defined at every value of its arguments, as `x^2 +
    MOD(a, 2)` is, MOD by a nonzero number being defined everywhere."""

    def has(part: sp.Basic) -> bool:
        return any(getattr(symbol, "name", None) in names for symbol in part.free_symbols)

    if any(has(divisor) for divisor in divisors):
        return False
    for part in sp.preorder_traversal(expression):
        if not has(part) or isinstance(
            part,
            (sp.Symbol, sp.Add, sp.Mul, Relational, sp.And, sp.Or, sp.Tuple, Vector),
        ):
            continue
        if isinstance(part, sp.Pow) and part.exp.is_nonnegative is True:
            continue
        if isinstance(part, _DEFINED_EVERYWHERE):
            continue
        if isinstance(part, Modulo) and part.args[1].is_zero is False:
            continue
        return False
    return True


def _real_zeros(factor: sp.Basic) -> list[dict[sp.Symbol, sp.Basic]] | None:
    """The zeros of `factor`, in real parameters, as substitutions, or None if they
    can't be listed exactly: those of a factor linear in a parameter (see
    `_listed_zeros`), and the real values of one parameter, solved for it."""
    parameters = sorted(factor.free_symbols, key=sp.default_sort_key)
    zeros = _listed_zeros(factor, parameters)
    if zeros is not None or len(parameters) != 1:
        return zeros
    (parameter,) = parameters
    if _odd_root_inside(factor, parameter):
        # Sympy can't be trusted with it (see `_odd_root_inside`).
        found = _relation_by_pieces(sp.Eq(factor, 0), parameter)
    else:
        try:
            found = sp.solveset(factor, parameter, sp.S.Reals)
        except Exception:
            return None
    if not isinstance(found, sp.FiniteSet):
        return None
    return [{parameter: value} for value in found.args]


def _defined_with(
    expression: sp.Basic,
    divisors: Sequence[sp.Basic],
    zero: dict[sp.Symbol, sp.Basic],
    samples: Samples,
) -> bool | None:
    """Whether the equation `expression`, which divided by `divisors` as written, is
    defined for some value of its variable where the parameters take the values
    `zero`: False where it is undefined for every value, as `x/k = 1` is at `k = 0`,
    True where it is shown defined, and None where neither is shown. A conjunction is
    undefined where one of its relations is, and a disjunction where all are. A
    parameter given None stands for all its values (see `_defined_throughout`)."""
    if None in zero.values():
        names = {symbol.name for symbol in zero}
        return True if _defined_throughout(expression, divisors, names) else None
    named = {symbol.name: value for symbol, value in zero.items()}

    def put(part: sp.Basic) -> sp.Basic:
        return part.xreplace(
            {
                symbol: named[symbol.name]
                for symbol in part.free_symbols
                if getattr(symbol, "name", None) in named
            }
        )

    def relation(part: sp.Basic) -> bool | None:
        if isinstance(part, (sp.Or, sp.And, Vector)):
            found = [relation(each) for each in part.args]
            if isinstance(part, sp.Or):
                return True if True in found else False if all(
                    each is False for each in found
                ) else None
            return False if False in found else True if all(found) else None
        if isinstance(part, Relational):
            part = part.lhs - part.rhs
        if not isinstance(part, sp.Expr):
            return None
        part = put(part)
        if part.has(sp.nan, sp.zoo):
            return False
        shown = True
        for power in part.atoms(sp.Pow):
            if power.exp.is_negative is False:
                continue
            if vanishes(power.base) is True:
                return False
            if not _not_identically_zero(power.base, samples):
                shown = None
        return shown

    try:
        found = relation(expression)
        if found is False:
            return False
        for divisor in divisors:
            placed = put(divisor)
            if placed.has(sp.nan, sp.zoo) or vanishes(placed) is True:
                return False
            if not _not_identically_zero(placed, samples):
                found = None
    except Exception:
        return None
    return found


def _product_reality(
    value: sp.Mul, defined: _Defined
) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for a product."""
    known = [factor for factor in value.args if _real_wherever(factor, defined)]
    unknown = [factor for factor in value.args if not _real_wherever(factor, defined)]
    scale = sp.Mul(*known)
    if not unknown:
        return sp.true, value
    vanishing = _vanishing_where_defined(scale, defined)
    if vanishing is None:
        return None
    if len(unknown) == 1 and not unknown[0].free_symbols:
        # A number that isn't real, times a real value, is real where that is 0, and is
        # 0 there.
        real = _real_number(unknown[0])
        if real is None:
            return None
        return (sp.true, value) if real else (vanishing, sp.S.Zero)
    if len(unknown) == 1:
        found = _reality(unknown[0], defined)
        if found is None:
            return None
        condition, rewritten = found
        return sp.Or(condition, vanishing), scale * rewritten
    numbers = [factor for factor in unknown if not factor.free_symbols]
    others = [factor for factor in unknown if factor.free_symbols]
    if len(others) != 1 or scale.free_symbols:
        return None
    return _turned_root(scale * sp.Mul(*numbers), others[0])


def _turned_root(number: sp.Basic, root: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for a complex number times a root of a real value: `number*w^r` for a
    rational `r` that is no integer. The principal root of a negative `w` has the
    argument `pi*r`."""
    if not isinstance(root, sp.Pow):
        return None
    base, exponent = root.args
    if not exponent.is_Rational or exponent.is_Integer:
        return None
    if base.is_extended_real is not True:
        return None
    turned = sp.simplify(sp.expand_complex(number * sp.exp(sp.I * sp.pi * exponent)))
    positive, negative = _real_number(number), _real_number(turned)
    if positive is None or negative is None:
        return None
    alternatives = []
    if positive:
        alternatives.append(sp.Gt(base, 0))
    if negative:
        alternatives.append(sp.Lt(base, 0))
    if exponent.is_positive:
        alternatives.append(sp.Eq(base, 0))
    condition = sp.Or(*alternatives)
    if negative and not positive:
        return condition, turned * (-base) ** exponent
    return condition, number * root


def _real_number(number: sp.Basic) -> bool | None:
    """Whether the number `number` is real, decided exactly, or None."""
    if number.is_extended_real is not None:
        return bool(number.is_extended_real)
    part = sp.simplify(sp.im(sp.expand_complex(number)))
    return None if part.is_zero is None else bool(part.is_zero)


def _power_reality(
    value: sp.Pow, defined: _Defined
) -> tuple[sp.Basic, sp.Basic] | None:
    """`_reality` for a power: of a reciprocal, real where its base is, of another
    integer power of a real base, real wherever defined, and of a root, real where the
    base is real and not negative, or positive for a negative exponent. A root of a
    power, `w^(2/3)`, is decided for a real base only, since it may be real for some
    that aren't."""
    base, exponent = value.args
    if exponent == -1:
        found = _reality(base, defined)
        if found is None:
            return None
        condition, rewritten = found
        return condition, 1 / rewritten
    if exponent.is_Integer:
        found = _reality(base, defined)
        if found is None or found[0] is not sp.true:
            return None
        return sp.true, value
    if not exponent.is_Rational:
        return None
    if abs(exponent.p) != 1 and base.is_extended_real is not True:
        return None
    found = _reality(base, defined)
    if found is None:
        return None
    condition, rewritten = found
    sign = sp.Ge(rewritten, 0) if exponent.is_positive else sp.Gt(rewritten, 0)
    return sp.And(condition, sign), rewritten**exponent


def _condition_stated(
    condition: sp.Basic, context: Context, values: Sequence[sp.Basic] = ()
) -> sp.Basic | None:
    """`condition`, on the parameters of a solution, as an answer states it: in a
    single real parameter, solved for it, `true` where it holds for every value of
    the parameter's declared domain and `false` where it holds for none; in several,
    as it is. None for a parameter not declared real.

    A condition in one parameter that isn't solved exactly (see `_holding`) is stated
    as it is, with each relation in it that holds for every value of the parameter or
    for none decided: `x^2 = a*#e^a - 1` has `SQRT(a*#e^a - 1)` where `a*#e^a - 1 >=
    0`. So is an inequality in a function of the parameter that repeats, whose
    solutions are ranges in every period, which no finite answer lists: `x^2 =
    SIN(a)` has `SQRT(SIN(a))` where `SIN(a) >= 0`, not where `0 <= a <= pi` only.

    A value of the parameter at which one of `values`, the solution's, is undefined
    is not held against the condition, since there is no solution there to state it
    for: `LN(a^2)` is real wherever it is defined."""
    if isinstance(condition, BooleanAtom):
        return condition
    symbols = condition.free_symbols
    if len(symbols) != 1:
        return condition
    (parameter,) = symbols
    if parameter.is_extended_real is not True:
        return None
    declared = Converter(context).declared_range(parameter)
    holds = _holding(condition, parameter)
    if holds is None:
        return _decided_relations(condition, parameter, declared)
    if declared.is_subset(holds) is True:
        return sp.true
    fails = sp.Complement(declared, holds)
    if (
        values
        and isinstance(fails, sp.FiniteSet)
        and all(
            any(_undefined_at(value, {parameter: point}) for value in values)
            for point in fails.args
        )
    ):
        return sp.true
    narrowed = sp.Intersection(holds, declared)
    if narrowed is sp.S.EmptySet:
        return sp.false
    written = _along_the_line(holds, parameter)
    if narrowed != holds and not narrowed.has(sp.Intersection, sp.Complement):
        shorter = _along_the_line(narrowed, parameter)
        if sp.count_ops(shorter) < sp.count_ops(written):
            return shorter
    return written


def under_conditions(
    value: sp.Basic, conditions: Sequence[sp.Basic], context: Context
) -> sp.Basic | None:
    """A solution `IF(c, v)` found for a relation that holds where `conditions`, on the
    parameters, do: `v` where they imply `c`, None where they contradict it, and the
    solution as it is otherwise or where that isn't decided. Both are solved exactly
    for their one real parameter, in its declared domain: under `a > 0` the solution
    `IF(a >= 0, SQRT(a))` of `x^2 = a` is `SQRT(a)`, and under `a < 0` none."""
    if not (isinstance(value, sp.Piecewise) and len(value.args) == 1):
        return value
    ((inner, condition),) = value.args
    given = sp.And(*conditions)
    symbols = condition.free_symbols | given.free_symbols
    if len(symbols) != 1:
        return value
    (parameter,) = symbols
    if parameter.is_extended_real is not True:
        return value
    holds, granted = _holding(condition, parameter), _holding(given, parameter)
    if holds is None or granted is None:
        return value
    try:
        granted = sp.Intersection(granted, Converter(context).declared_range(parameter))
        if granted.is_subset(holds) is True:
            return inner
        if sp.Intersection(granted, holds) is sp.S.EmptySet:
            return None
    except Exception:
        return value
    return value


def _along_the_line(holds: sp.Set, parameter: sp.Symbol) -> sp.Basic:
    """The relation saying that `parameter` is in `holds`, a union of intervals and
    points, each piece in order along the real line: `a <= -2 OR a >= 2`."""
    pieces = holds.args if isinstance(holds, sp.Union) else (holds,)
    ordered = sorted(pieces, key=lambda piece: piece.inf)
    return InOrderOr(*(piece.as_relational(parameter) for piece in ordered))


# Narrowing the domain, deciding each relation and writing each branch of the
# answer can all ask for the same set.
@cacheit
def _holding(condition: sp.Basic, parameter: sp.Symbol) -> sp.Set | None:
    """The real values of `parameter` at which `condition` holds, solved exactly as
    finitely many points and ranges, or None."""
    if condition is sp.true:
        return sp.S.Reals
    if condition is sp.false:
        return sp.S.EmptySet
    if isinstance(condition, (sp.And, sp.Or)):
        parts = [_holding(part, parameter) for part in condition.args]
        if any(part is None for part in parts):
            return None
        join = sp.Intersection if isinstance(condition, sp.And) else sp.Union
        return join(*parts)
    if not isinstance(condition, Relational):
        return None
    if _odd_root_inside(condition, parameter):
        # Sympy can't be trusted with it (see `_odd_root_inside`).
        return _relation_by_pieces(condition, parameter)
    if isinstance(condition, _ORDERINGS):
        # A sine or cosine crosses every level strictly between -1 and 1
        # infinitely often. The intervals in one period can't answer this
        # question about the whole line (see `_repeating`).
        for wave, level in (condition.args, condition.args[::-1]):
            if (
                wave.func in (sp.sin, sp.cos)
                and wave.args[0] == parameter
                and level.is_number
                and level.is_real
                and positivity.positive(1 - level**2)
            ):
                return None
    try:
        holds = sp.solveset(condition, parameter, sp.S.Reals)
    except Exception:
        return None
    if holds.has(sp.ConditionSet) or not holds.is_subset(sp.S.Reals):
        return None
    if holds.has(sp.ImageSet):
        # Points in every period, which only an arbitrary integer lists.
        return None
    if _repeating(condition, parameter) and not (
        _period(condition, parameter) is not None
        and holds in (sp.S.Reals, sp.S.EmptySet)
    ):
        # The ranges of one period, or undecided (see `_repeating`).
        return None
    return holds


#: The relations that order their sides.
_ORDERINGS = (sp.StrictLessThan, sp.LessThan, sp.StrictGreaterThan, sp.GreaterThan)


# SymPy limitation, documented and still in 1.15.0rc3: solveset solves an inequality in
# a periodic function over one period only, `sin(a) >= 0` being `Interval(0, pi)`, with
# nothing in the answer to say so. solve_univariate_inequality restricts an unbounded
# domain to `[0, period)` unless the function's range decides the inequality for every
# value, as its docstring notes: "the solution returned for trigonometric inequalities
# are restricted in its periodic interval".
def _repeating(relation: Relational, parameter: sp.Symbol) -> bool:
    """Whether `relation` is an inequality whose solutions in `parameter` sympy may give
    for one period only: one with a period in it, or with a function of it that repeats
    (see `periodic`), as `SIN(a) + a >= 0`. Only its answers that it holds for every
    value or for none are those of the whole line, and only where the relation itself
    has a period, so that sympy decided them over the function's whole range."""
    return isinstance(relation, _ORDERINGS) and (
        periodic(relation, parameter) or _period(relation, parameter) is not None
    )


def _decided_relations(
    condition: sp.Basic, parameter: sp.Symbol, declared: sp.Set
) -> sp.Basic:
    """`condition` with each relation in it that holds for every value of `parameter`
    in `declared` made `true`, and each that holds for none `false`."""
    decided = {}
    for relation in condition.atoms(Relational):
        holds = _holding(relation, parameter)
        if holds is None:
            continue
        if declared.is_subset(holds) is True:
            decided[relation] = sp.true
        elif sp.Intersection(holds, declared) is sp.S.EmptySet:
            decided[relation] = sp.false
    return condition.xreplace(decided)


# -- formatting answers -------------------------------------------------------


def _equated(variable: sp.Symbol, value: sp.Basic, context: Context) -> sp.Basic:
    """`x = value`, with the value in normal form like every answer, and, as Simplify
    writes them, an arctangent that is a rational multiple of pi written as one and
    sums of logarithms in their normal form (see `scalars.scalar_form`): a root of
    `SIN(2*x) = COS(3*x)` is `pi/10`, not the arctangent of a nest of radicals, and
    `LN(72/53)/10` isn't split into the logarithms of primes. A family of solutions is
    its offset so written, plus its multiples of the step, each in normal form: `pi/4 +
    pi*@n1`, not `pi*(@n1 + 1/4)`, and `1 + pi*@n1/LN(2)`, not one quotient. A value with
    a complex number in it is written once it is an answer (see
    `complex_forms.complex_value_written`)."""
    return _relation(sp.Eq, variable, _value_written(value, context))


def family_written(value: sp.Basic, context: Context) -> sp.Basic | None:
    """A family of solutions, written with arbitrary integers, as `_equated` writes it,
    or None for any other value. A family under a condition, `IF(c, v)`, is written
    as `v` is."""
    if not any(_is_integer_index(symbol) for symbol in value.free_symbols):
        return None
    inner = _family_guarded(value)
    if not isinstance(inner, sp.Expr) or isinstance(inner, sp.Piecewise):
        return None
    if not any(_is_integer_index(symbol) for symbol in inner.free_symbols):
        return None
    return _value_written(value, context)


def _family_guarded(value: sp.Basic) -> sp.Basic:
    """`v` for a value `IF(c, v)`, and any other value as it is."""
    if isinstance(value, sp.Piecewise) and len(value.args) == 1:
        return value.args[0][0]
    return value


def _value_written(value: sp.Basic, context: Context) -> sp.Basic:
    """A solution as `_equated` writes it."""
    inner = _family_guarded(value)
    if inner is not value and any(
        _is_integer_index(symbol) for symbol in inner.free_symbols
    ):
        ((_, condition),) = value.args
        return sp.Piecewise(
            (_value_written(inner, context), scalar_form(condition, context))
        )
    integers = [symbol for symbol in value.free_symbols if _is_integer_index(symbol)]
    if integers and isinstance(value, sp.Expr) and not isinstance(value, sp.Piecewise):
        spread = sp.expand(value, log=False)
        if not _linear_in(spread, integers):
            # A family that is no offset plus multiples of steps, as one of the
            # solutions Lambert W gives, with its integer for the branch, is written
            # whole.
            return scalar_form(value, context)
        offset = spread.xreplace({integer: sp.S.Zero for integer in integers})
        steps = spread - offset
        if not steps.has(*integers) or offset.has(*integers):
            return scalar_form(value, context)
        terms = [
            scalar_form(sp.Add(*parts), context)
            for parts in _by_integer(steps, integers)
        ]
        if offset != 0:
            terms.insert(0, _value_written(offset, context))
        return sp.Add(*terms)
    if value.has(sp.atan):
        value = value.replace(sp.atan, arctangent)
    return scalar_form(value, context)


def _linear_in(value: sp.Basic, integers: list[sp.Symbol]) -> bool:
    """Whether `value` is a polynomial of degree at most 1 in the `integers`."""
    try:
        return sp.Poly(value, *integers).total_degree() <= 1
    except Exception:
        return False


def _by_integer(steps: sp.Basic, integers: list[sp.Symbol]) -> list[list[sp.Basic]]:
    """The terms of the multiples of the steps of a family, by the arbitrary integer
    they are in, in the order of the integers' names."""
    groups: dict[sp.Symbol, list[sp.Basic]] = {}
    for term in sp.Add.make_args(steps):
        owner = min(
            (integer for integer in integers if term.has(integer)),
            key=lambda integer: integer.name,
        )
        groups.setdefault(owner, []).append(term)
    return [groups[integer] for integer in sorted(groups, key=lambda i: i.name)]


def _relation(func, left: sp.Basic, right: sp.Basic) -> sp.Basic:
    """A relation built unevaluated, as the engine builds every relation."""
    try:
        return func(left, right, evaluate=False)
    except Exception:
        return func(left, right)


def _answers(
    variable: sp.Symbol, values: Iterable[sp.Basic], context: Context
) -> tuple[sp.Basic, ...]:
    """`x = value` for each distinct value, in `_ordered` order. Duplicates are removed
    again after normalization, since different-looking values can be equal.
    """
    written = (_equated(variable, _tidied(value), context) for value in _ordered(values))
    return tuple(dict.fromkeys(written))


def _tidied(value: sp.Basic) -> sp.Basic:
    """`value` in the plainer of the forms a solver may produce: `SQRT(r^2 - x^2)` for
    `SQRT(-(x + r)*(x - r))`, `LN(3)/(LN(3) - LN(2))` for `-LN(3)/(LN(2) - LN(3))`, and
    `LN(x)` for `LN(ABS(x)) + #i*PHASE(x)`.
    """
    try:
        value = polar_logarithms(value)
        value = value.replace(_factored_radicand, _expanded_radicand)
        return _unnegated(value)
    except Exception:
        return value


def _factored_radicand(part: sp.Basic) -> bool:
    return (
        part.is_Pow
        and part.exp in (sp.S.Half, -sp.S.Half)
        and part.base.is_Mul
        and any(factor.is_Add for factor in part.base.args)
        and bool(part.base.free_symbols)
    )


def _expanded_radicand(part: sp.Basic) -> sp.Basic:
    expanded = sp.expand(part.base)
    if sp.count_ops(expanded) > sp.count_ops(part.base):
        return part
    return sp.Pow(expanded, part.exp)


def _unnegated(value: sp.Basic) -> sp.Basic:
    if not value.is_Mul:
        return value
    coefficient, rest = value.as_coeff_Mul()
    if not coefficient.is_negative:
        return value
    factors = sp.Mul.make_args(rest)
    for index, factor in enumerate(factors):
        base = factor.base if factor.is_Pow and factor.exp == -1 else None
        if base is None or not base.is_Add or not base.is_number:
            continue
        if not base.is_extended_negative:
            continue
        others = factors[:index] + factors[index + 1 :]
        flipped = sp.Add(*(-term for term in base.args))
        return sp.Mul(-coefficient, *others, sp.Pow(flipped, -1))
    return value


def _imaginary(value: sp.Basic) -> bool:
    """Whether `value` is proved to have an imaginary component.

    For a number, its imaginary part is evaluated with the error bounded, and found
    nonzero beyond the bound: that is a proof. Ferrari's real roots, written with `#i`
    terms that cancel, evaluate to an imaginary part no larger than its error, so they
    are not imaginary; a value whose imaginary part can't be decided either way is
    kept. A parametric value must be proved non-real by sympy.
    """
    try:
        if value.free_symbols:
            return value.is_extended_real is False
        if value.is_extended_real:
            return False
        part = sp.im(value)
        if part.is_zero is not None:
            return part.is_zero is False
        return part.evalf(_PROVING, strict=True) != 0
    except Exception:
        return False


#: The digits to which an imaginary part is evaluated to prove it nonzero.
_PROVING = 30


def _complex(value: sp.Basic) -> complex | None:
    try:
        return complex(value.evalf())
    except Exception:
        return None


# -- inspecting expressions ---------------------------------------------------


def _elements(expression: sp.Basic) -> list[sp.Basic]:
    """The elements of a vector, or an empty list if this isn't a vector."""
    if isinstance(expression, Vector):
        return list(expression.args)
    return []


def _symbols_of(expression: sp.Basic) -> dict[str, sp.Symbol]:
    """The expression's symbols by name, so their domain declarations are preserved when
    the user names a variable.
    """
    return {
        symbol.name: symbol
        for symbol in expression.free_symbols
        if type(symbol) is sp.Symbol
    }


def _named_in(expression: sp.Basic) -> list[str]:
    return list(_symbols_of(expression))


# -- the order of solutions ------------------------------------------------------------


def listed_in_order(rows: Sequence[tuple[sp.Basic, ...]]) -> list[tuple[sp.Basic, ...]]:
    """The solutions of `SOLUTIONS` (one value per variable in each row) in order:
    programs take the k-th solution, so the order is part of the answer. The rows are
    ordered lexicographically by their values, each variable's values as `_ordered`
    puts them: `[[-2, -1], [-1, -2], [1, 2], [2, 1]]`. `SOLVE` writes its disjunction in
    the same order, with or without an interval."""
    rows = list(dict.fromkeys(rows))
    if len(rows) < 2:
        return rows
    width = len(rows[0])
    places = []
    for column in range(width):
        values = [row[column] if column < len(row) else sp.S.Zero for row in rows]
        places.append({value: place for place, value in enumerate(_ordered(values))})
    return sorted(
        rows,
        key=lambda row: tuple(
            places[column].get(value, 0) for column, value in enumerate(row[:width])
        ),
    )


def _ordered(values: Iterable[sp.Basic]) -> list[sp.Basic]:
    """The distinct solutions of one variable in output order, the order of `SOLUTIONS`,
    of `SOLVE` and of the soLve command:

    1. Real numbers, ascending: `[-5, 0, 1, 7]`, `[-SQRT(2), 1/2, SQRT(2)]`.
    2. Then numbers that are not real, by their real part, ascending, then by the size
       of their imaginary part, of a conjugate pair the one with the positive imaginary
       part first: `[-1 + #i, -1 - #i, -1 + 2*#i, -1 - 2*#i, #i, -#i]`.
    3. Then symbolic values, by the names of their variables in alphabetical order
       (`[a, a*b, b]`), then by their form `r + k*u`, with `r` the terms without a
       variable and `k` a rational coefficient: those of one `u` together, by `r` as
       numbers are ordered, then by `k`: `[a - 1, a, a + 1]`, `[-a, a, 2*a]`,
       `[-SQRT(a), SQRT(a)]`, `[ASIN(a), pi - ASIN(a)]`. Two values that differ in the
       sign of a radical, as the roots of `x^2 + b*x + c` do, are next to each other,
       the one with the radical subtracted first, or where the difference is imaginary,
       the one with the imaginary part added (see `_partners_together`).
    4. Then families of solutions with no offset and step, as Lambert W's, after its
       members that are written out: `[LAMBERTW(1) - a, LAMBERTW(1, @n1) - a]`. They
       are ordered as symbolic values are.
    5. Then values under a condition, `IF(c, v)`, those under one condition together,
       the conditions in canonical order, the values `v` under each in this order.

    Any other family of solutions, written with arbitrary integers, goes where its
    offset, the value with each of them 0, does, after a value equal to the offset and
    before a family of a longer step there: `[pi*@n1 - pi/6, pi*@n1 + pi/6]`, `[0,
    pi*@n1]`.

    Numbers are compared exactly: their approximations order those they tell apart, and
    the sign of the difference, proved by an enclosure, the others, so that `SQRT(2) +
    10^20` comes before a fraction above it in the 20th decimal (see `_by_size`). Values
    that no rule tells apart come in canonical order, so the order of the solutions
    doesn't depend on the order they were found in.
    """
    return _in_order(list(dict.fromkeys(values)))


def _in_order(values: list[sp.Basic]) -> list[sp.Basic]:
    """Sort as in `_ordered`, preserving the number of entries."""
    if len(values) < 2:
        return values
    placed = sorted(map(_placed, values), key=functools.cmp_to_key(_compared))
    return _partners_together([each.value for each in placed])


#: The kinds of solution, in the order they are listed in (see `_ordered`).
_REAL, _NONREAL, _SYMBOLIC, _FAMILY, _CONDITIONAL = range(5)


@dataclass
class _Placed:
    """A solution with what places it in output order (see `_ordered`)."""

    value: sp.Basic
    kind: int
    #: The approximation of a number, or of the terms `r` of a symbolic value.
    number: complex = 0j
    #: For a family of solutions: its offset, placed, and the size of its step.
    offset: _Placed | None = None
    step: sp.Basic = sp.S.Zero
    #: For a symbolic value `r + k*u`: the names of its variables, `u`'s sort key, `r`
    #: and `k`.
    names: tuple[str, ...] = ()
    form: tuple = ()
    constant: sp.Basic = sp.S.Zero
    coefficient: sp.Rational = sp.S.One
    #: For a value under a condition: the condition's sort key and the value, placed.
    condition: tuple = ()
    inner: _Placed | None = None
    #: The approximation to `_PROVING` digits, once it is needed.
    fine: complex | None = None

    def finely(self) -> complex:
        """The value approximated to `_PROVING` digits."""
        if self.fine is None:
            self.fine = complex(sp.N(self.value, _PROVING))
        return self.fine

    def parts(self) -> tuple[sp.Basic, sp.Basic] | None:
        """The real and imaginary parts of a number, where it is small enough for them
        to be taken exactly."""
        if sp.count_ops(self.value) > _EXACT_PARTS:
            return None
        return sp.re(self.value), sp.im(self.value)


def _placed(value: sp.Basic) -> _Placed:
    parts = _family_parts(value)
    if parts is not None:
        offset, step = parts
        base = _placed(offset)
        return _Placed(
            value, base.kind, _approximately(step) or 0j, offset=base, step=step
        )
    if isinstance(value, sp.Piecewise) and len(value.args) == 1:
        inner, condition = value.args[0]
        return _Placed(
            value,
            _CONDITIONAL,
            condition=sp.default_sort_key(condition),
            inner=_placed(inner),
        )
    if any(_is_integer_index(symbol) for symbol in value.free_symbols):
        # A family with no offset and step (see `_family_parts`).
        return replace(_symbolic(value), kind=_FAMILY)
    number = _approximately(value)
    if number is None:
        return _symbolic(value)
    if number.imag:
        size = abs(number)
        if abs(number.imag) > _IMAGINARY * size:
            return _Placed(value, _NONREAL, number)
        if _imaginary(value):
            # A small imaginary part, proved nonzero, whose sign the approximation may
            # not give.
            return _Placed(value, _NONREAL, complex(sp.N(value, _PROVING)))
    return _Placed(value, _REAL, complex(number.real))


#: An imaginary part this large beside the number's size is no error of its
#: approximation: smaller ones are proved nonzero (see `_imaginary`).
_IMAGINARY = 1e-9


def _symbolic(value: sp.Basic) -> _Placed:
    """A symbolic value placed by its variables and its form `r + k*u`."""
    names = tuple(sorted(symbol.name for symbol in value.free_symbols))
    written = value
    if sp.count_ops(value) <= _PARTNER_SIZE:
        try:
            written = sp.expand(value)
        except Exception:
            written = value
    terms = sp.Add.make_args(written)
    constant = sp.Add(*(term for term in terms if not term.free_symbols))
    variable = sp.Add(*(term for term in terms if term.free_symbols))
    coefficient, rest = variable.as_coeff_Mul()
    if not coefficient.is_Rational:
        coefficient, rest = sp.S.One, coefficient * rest
    number = _approximately(constant) if constant.is_number else None
    if number is None:
        constant, number = sp.S.Zero, 0j
    return _Placed(
        value,
        _SYMBOLIC,
        number,
        names=names,
        form=sp.default_sort_key(rest),
        constant=constant,
        coefficient=coefficient,
    )


def _compared(one: _Placed, other: _Placed) -> int:
    """-1, 0 or 1 as `one` comes before, with or after `other` (see `_ordered`)."""
    first, second = one.offset or one, other.offset or other
    if first.kind != second.kind:
        return -1 if first.kind < second.kind else 1
    order = _compared_places(first, second)
    if order:
        return order
    if (one.offset is None) != (other.offset is None):
        # A value before a family of solutions with it as the offset.
        return -1 if one.offset is None else 1
    if one.offset is not None:
        order = _by_size(
            abs(one.number), abs(other.number), lambda: one.step - other.step
        )
        if order:
            return order
    keys = sp.default_sort_key(one.value), sp.default_sort_key(other.value)
    return bool(keys[0] > keys[1]) - bool(keys[0] < keys[1])


def _compared_places(one: _Placed, other: _Placed) -> int:
    """The order of two values of the same kind by where they lie, 0 where that is the
    same place or isn't told."""
    if one.kind == _CONDITIONAL:
        if one.condition != other.condition:
            return -1 if bool(one.condition < other.condition) else 1
        return _compared(one.inner, other.inner)
    if one.kind in (_SYMBOLIC, _FAMILY):
        if one.names != other.names:
            return -1 if one.names < other.names else 1
        if one.form != other.form:
            return -1 if bool(one.form < other.form) else 1
        order = _by_parts(one.number, other.number, one.constant, other.constant)
        if order:
            return order
        return bool(one.coefficient > other.coefficient) - bool(
            one.coefficient < other.coefficient
        )
    if one.kind == _REAL:
        return _by_size(
            one.number.real, other.number.real, lambda: one.value - other.value
        )
    parts = _Parts(one, other)
    order = _by_size(
        one.number.real, other.number.real, parts.real, parts.finer_real
    )
    if order:
        return order
    order = _by_size(
        abs(one.number.imag),
        abs(other.number.imag),
        parts.imaginary,
        parts.finer_imaginary,
    )
    if order:
        return order
    # Of a conjugate pair, the one with the positive imaginary part first.
    return (one.number.imag < 0) - (other.number.imag < 0)


class _Parts:
    """The differences of the real parts and of the sizes of the imaginary parts of two
    numbers, for `_by_size`: exact where the numbers are small enough, else None, and
    approximated to `_PROVING` digits."""

    def __init__(self, one: _Placed, other: _Placed) -> None:
        self.one, self.other = one, other

    def real(self) -> sp.Basic | None:
        parts = self.one.parts(), self.other.parts()
        if None in parts:
            return None
        return parts[0][0] - parts[1][0]

    def imaginary(self) -> sp.Basic | None:
        parts = self.one.parts(), self.other.parts()
        if None in parts:
            return None
        return sp.Abs(parts[0][1]) - sp.Abs(parts[1][1])

    def finer_real(self) -> float:
        return self.one.finely().real - self.other.finely().real

    def finer_imaginary(self) -> float:
        return abs(self.one.finely().imag) - abs(self.other.finely().imag)


#: The largest number, in operations, whose real and imaginary parts are taken exactly
#: to order it: those of a quartic's roots by Ferrari's formula take seconds.
_EXACT_PARTS = 40


def _by_parts(
    one: complex, other: complex, exact_one: sp.Basic, exact_other: sp.Basic
) -> int:
    """The order of two numbers that may not be real, by their real parts and then by
    their imaginary parts."""
    if exact_one == exact_other:
        return 0
    order = _by_size(
        one.real, other.real, lambda: sp.re(exact_one) - sp.re(exact_other)
    )
    if order:
        return order
    return _by_size(
        one.imag, other.imag, lambda: sp.im(exact_one) - sp.im(exact_other)
    )


def _by_size(
    one: float,
    other: float,
    difference: Callable[[], sp.Basic | None],
    finer: Callable[[], float] | None = None,
) -> int:
    """-1, 0 or 1 as a real number is below, equal to or above another, as told by
    their approximations `one` and `other` where these lie apart by more than their
    error, otherwise by the sign of their exact `difference`, proved by an enclosure,
    or else by the difference approximated to more digits (`finer`, by default the
    exact difference's); 0 where nothing tells.

    The order of approximate values, which are floats in sympy, is decided exactly
    too: two of them that differ beyond the digits of a Python float are told apart."""
    if abs(one - other) > _APART * max(abs(one), abs(other)):
        return -1 if one < other else 1
    try:
        exact = difference()
        if exact is not None:
            if exact.is_Number:
                return bool(exact > 0) - bool(exact < 0)
            sign = positivity.sign(exact)
            if sign is not None:
                return sign
        if finer is not None:
            number = finer()
        elif exact is not None:
            number = complex(sp.N(exact, _PROVING)).real
        else:
            return 0
    except Exception:
        return 0
    if abs(number) > _APART_FINER * max(abs(one), abs(other)):
        return 1 if number > 0 else -1
    return 0


#: How far apart, relative to their size, approximations to 15 digits are told apart.
_APART = 1e-12

#: The same for approximations to `_PROVING` digits.
_APART_FINER = 1e-25


def _partners_together(values: list[sp.Basic]) -> list[sp.Basic]:
    """`values` with each symbolic value next to its partner (see `_partners`), in the
    place of the first of the two, the one with the radical subtracted first: `[-(SQRT(b^2
    - 4*c) + b)/2, (SQRT(b^2 - 4*c) - b)/2]`. Where the two differ by an imaginary term,
    the one with it added comes first, as of a conjugate pair of numbers. Values under
    one condition, `IF(c, v)`, are partners as their values `v` are."""
    bare: dict[int, tuple[sp.Basic | None, sp.Basic]] = {}
    for index, value in enumerate(values):
        if any(
            _is_integer_index(symbol)
            for symbol in _family_guarded(value).free_symbols
        ):
            continue
        condition = None
        if isinstance(value, sp.Piecewise) and len(value.args) == 1:
            value, condition = value.args[0]
        if not value.is_number and not isinstance(value, sp.Piecewise):
            bare[index] = (condition, value)
    if len(bare) < 2:
        return values
    symbolic = list(bare)
    paired: dict[int, list[sp.Basic]] = {}
    taken: set[int] = set()
    for place, index in enumerate(symbolic):
        if index in taken:
            continue
        condition, value = bare[index]
        for other in symbolic[place + 1 :]:
            if other in taken or bare[other][0] != condition:
                continue
            if _partners(value, bare[other][1]):
                taken.update((index, other))
                first = _minus_first(value, bare[other][1])
                paired[index] = [values[index], values[other]]
                if not first:
                    paired[index].reverse()
                break
    if not paired:
        return values
    ordered: list[sp.Basic] = []
    for index, value in enumerate(values):
        if index in paired:
            ordered.extend(paired[index])
        elif index not in taken:
            ordered.append(value)
    return ordered


def _minus_first(one: sp.Basic, other: sp.Basic) -> bool:
    """Whether of a pair of partners `one` comes first: the one with the radical
    subtracted, or where they differ by an imaginary term, the one with it added."""
    try:
        difference = sp.expand(one - other)
        imaginary = difference.as_coefficient(sp.I)
        if imaginary is not None:
            return not imaginary.could_extract_minus_sign()
        return difference.could_extract_minus_sign()
    except Exception:
        return True


def _family_parts(value: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """The offset of a family of solutions written with arbitrary integers, the value
    with each of them 0, and the size of its step, by which families of one offset are
    ordered; None for a value without an arbitrary integer, and for a family with no
    offset and step, as one of the solutions Lambert W gives, with its integer for the
    branch, which is placed after the symbolic values (see `_ordered`)."""
    if isinstance(value, sp.Piecewise) and len(value.args) == 1:
        # A family less some of its members.
        value = value.args[0][0]
    integers = [symbol for symbol in value.free_symbols if _is_integer_index(symbol)]
    if not integers or not _linear_in(sp.expand(value, log=False), integers):
        return None
    offset = value.xreplace({integer: sp.S.Zero for integer in integers})
    steps = (value - offset).xreplace({integer: sp.S.One for integer in integers})
    return offset, sp.Abs(steps)


def _approximately(value: sp.Basic) -> complex | None:
    """`value` as a float, to pick an order (never to decide a fact about it)."""
    if not value.is_number:
        return None
    try:
        return complex(sp.N(value, 15))
    except Exception:
        return None


def _radicals(expression: sp.Basic) -> int:
    return sum(
        1
        for power in expression.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer
    )


def _partners(one: sp.Basic, other: sp.Basic) -> bool:
    """Whether two symbolic solutions are the two signs of one root: values whose sum has
    fewer radicals than either, or that differ in the sign of their imaginary terms
    alone, as `(COS(pi/7) + #i*SIN(pi/7))*a^(2/7)` and its conjugate do."""
    if sp.count_ops(one) + sp.count_ops(other) > _PARTNER_SIZE:
        return False
    try:
        together = sp.expand(one + other)
        if _radicals(together) < min(_radicals(one), _radicals(other)):
            return True
        apart = sp.expand(one - other)
        return not together.has(sp.I) and apart.as_coefficient(sp.I) is not None
    except Exception:
        return False


#: The largest pair of solutions, in operations, compared as partners by expanding
#: their sum; larger ones are left unpaired.
_PARTNER_SIZE = 400
