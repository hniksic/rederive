"""The answers of `SOLVE`, `SOLUTIONS`, `NSOLVE` and `NSOLUTIONS`.

`solving` finds the solutions; this module reads the arguments of the four functions and
writes what they find in Derive 6's forms.

`SOLVE(u, x)` is a Boolean expression equivalent to `u`, in disjunctive normal form: `x
= -1 OR x = 1`, one disjunct per solution, `x = 2 AND y = 1` for a solution of a system,
`true` when every value solves `u` and `false` when none does. A disjunct may also be an
interval of an inequality, an equation left unsolved, or a condition on the parameters
under which every value is a solution (`R = 0`). Solutions that hold under the same
conditions on the parameters state them once: `(x = -2 OR x = 2) AND a = b`. With a
vector of relations as its first argument the answer is the vector of the solutions,
each with its conditions, instead.

`SOLUTIONS(u, x)` is the vector of the values `SOLVE` finds for `x`, or with a vector of
variables the matrix of the solutions, one row each; a free value is a new arbitrary
constant `@k`. It holds the solutions found: an equation left unsolved and a condition
on the parameters found beside the solutions of an equation are left out, so `[]` says
that none was found, not that there is none. A value that holds under a condition on
the parameters is `IF(condition, value)`, and a formula in none of the variables is
solved by every value where it holds: `SOLUTIONS(a = b, x)` is `[IF(a = b, @1)]`.

`NSOLVE` and `NSOLUTIONS` solve one equation in one variable numerically, in the forms
of `SOLVE` and `SOLUTIONS`: every root of a polynomial, or one real root of anything
else (why one, see `solving.numeric_roots`). `NSOLVE` answers `false` only where a
polynomial's roots or interval arithmetic prove there is no root, and a search that
finds none without proving it leaves the call as written; `NSOLUTIONS` lists the roots
found, `[]` when there are none.

A call of none of these forms stays as it is written. The answers are built from the
first argument as simplified, with equations not decided (see `pipeline._commanded`).

An exact solution that holds a complex number, `#i` or a root of a negative number, is
written by the code that writes a complex value in Simplify, so that Simplify leaves it
as it is: the solver finds a value and composes no form for it. So the solutions of `x^2
+ x + a^2 + 1 = 0` are `-1/2 + #i*SQRT(4*a^2 + 3)/2` and its conjugate, and those of `x^2
= 1 + 2*#i` have the root in rectangular form (see `pipeline.complex_value_written`).
What Simplify does further, in its rules for functions and in roots of complex numbers
under other roots, is not done: it may still rewrite `#i*TANH(a)`, over the exponential,
or `COS(pi/16)`, in radicals. Every other solution is written in normal form as a
quotient, `(1 - a)/2`, for which Simplify gives `1/2 - a/2`, since sympy multiplies a
number into a sum as it builds the product.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field

import sympy as sp
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.logic.boolalg import Boolean, BooleanAtom

from rederive.engine.context import Angle, Context, Precision
from rederive.engine.matrix_factoring import reduced_echelon
from rederive.engine.normal import normal_form_in
from rederive.engine.ordering import main_order
from rederive.engine.sets import is_set
from rederive.engine.solving import (
    Outcome,
    Within,
    _bounds_read,
    _cancels,
    absorbed_points,
    arbitrary,
    between,
    confined,
    crowding,
    family_written,
    listed_in_order,
    merged_ranges,
    merged_values,
    numeric_roots,
    one_answer,
    outcome,
    parameter_conditions,
    parameter_values,
    solved_range,
    under_conditions,
    unsatisfiable,
    unsolved_equation,
    within,
)
from rederive.engine.to_sympy import (
    DEGREE,
    InOrder,
    InOrderOr,
    Logical,
    StringLiteral,
    Vector,
    conjuncts_of,
    disjuncts_of,
    in_degrees,
)

__all__ = ["complex_written", "nsolve_head", "solutions_head", "solve_head"]

#: The solution domains the third argument may name.
_DOMAIN_WORDS = ("Real", "Complex")

#: Decides a relation free of variables: the pipeline's simplification with deciding on.
Decider = Callable[[sp.Basic], sp.Basic]


@dataclass(frozen=True)
class _Call:
    """The arguments of a solving function, read."""

    target: sp.Basic
    names: tuple[str, ...]
    #: Whether the variables were given as a vector, which makes SOLUTIONS a matrix.
    listed: bool
    real: bool
    bounds: tuple[sp.Basic, sp.Basic] | None


def _read(args: Sequence[sp.Basic], one: bool) -> _Call | None:
    """The arguments of `SOLVE`, `SOLUTIONS`, `NSOLVE` or `NSOLUTIONS`, or None for a call
    of no form they accept. `one` allows the target alone, whose variables are then
    found by the caller.

    Bounds confine one variable: with several, what they would confine is no form
    accepted, and the call stays as written rather than ignore them.
    """
    if not args or len(args) > 4 or (len(args) == 1 and not one):
        return None
    target, *rest = args
    if is_set(target) or isinstance(target, StringLiteral):
        return None
    names: tuple[str, ...] = ()
    listed = False
    if rest:
        names = _variables(rest[0])
        if not names or len(set(names)) != len(names):
            return None
        listed = isinstance(rest[0], Vector)
    real = False
    bounds = None
    if len(rest) == 2:
        word = _domain_word(rest[1])
        if word is None:
            return None
        real = word == "Real"
    elif len(rest) == 3:
        low, high = rest[1], rest[2]
        if not (_real_bound(low) and _real_bound(high)) or len(names) > 1:
            return None
        bounds = (low, high)
    return _Call(target, names, listed, real, bounds)


def _variables(argument: sp.Basic) -> tuple[str, ...]:
    """The variables a solving function names: one, or a vector of them, nested vectors
    read in order. Anything else names none."""
    if isinstance(argument, sp.Symbol) and not isinstance(argument, StringLiteral):
        return () if argument.name in _DOMAIN_WORDS else (argument.name,)
    if not isinstance(argument, Vector) or not argument.args:
        return ()
    names: list[str] = []
    for element in argument.args:
        inner = _variables(element)
        if not inner:
            return ()
        names.extend(inner)
    return tuple(names)


def _domain_word(argument: sp.Basic) -> str | None:
    if isinstance(argument, sp.Symbol) and argument.name in _DOMAIN_WORDS:
        return argument.name
    return None


def _real_bound(value: sp.Basic) -> bool:
    """Whether `value` can bound a search: a real number or an infinity."""
    if value in (sp.oo, -sp.oo):
        return True
    return (
        isinstance(value, sp.Expr)
        and value.is_number is True
        and value.is_extended_real is True
    )


# -- the first argument ---------------------------------------------------------


#: The connectives of a formula with an expression for an operand, `u AND v = w`, which
#: sympy declines (see `Logical`).
_CONNECTIVES = {"AND": sp.And, "OR": sp.Or, "NOT": sp.Not}


def _formula(target: sp.Basic) -> sp.Basic | None:
    """The first argument as one Boolean formula over relations, or None if it isn't
    one: a vector or matrix is the conjunction of its elements, an expression `u` the
    equation `u = 0`, also as an operand of `AND`, `OR` or `NOT`."""
    if isinstance(target, Logical):
        operator, *operands = target.args
        connective = _CONNECTIVES.get(str(operator))
        parts = [_formula(operand) for operand in operands]
        if connective is None or any(part is None for part in parts):
            return None
        return connective(*parts)
    if isinstance(target, Vector):
        parts = []
        for element in _leaves(target):
            part = _formula(element)
            if part is None:
                return None
            parts.append(part)
        return sp.And(*parts)
    if isinstance(target, Relational) and isinstance(target.lhs, Relational):
        # A chain the operand computed, as `DIF(v = h^2, h) = 0` does: `0 = 2*h = 0`
        # is the conjunction of its links.
        inner = _formula(target.lhs)
        if inner is None:
            return None
        link = target.func(target.lhs.rhs, target.rhs, evaluate=False)
        return sp.And(inner, link)
    if unsatisfiable(target):
        # No value of the variables satisfies it: `TAN(2*alpha) = 4*SQRT(3)/0` is
        # `TAN(2*alpha) = ±inf`.
        return sp.false
    if isinstance(target, (BooleanAtom, Relational)):
        return target
    if isinstance(target, (sp.And, sp.Or, sp.Not, sp.Xor, sp.Implies, sp.Equivalent)):
        return target
    if type(target) is sp.Symbol:
        # A variable is a `Boolean` to sympy, but it is the equation `x = 0` here.
        return sp.Eq(target, 0, evaluate=False)
    if isinstance(target, Boolean) or isinstance(target, StringLiteral):
        return None
    if isinstance(target, sp.Expr) and not is_set(target):
        return sp.Eq(target, 0, evaluate=False)
    return None


def _leaves(vector: Vector) -> list[sp.Basic]:
    """The elements of a vector, a matrix read row by row."""
    found = []
    for element in vector.args:
        if isinstance(element, Vector):
            found.extend(_leaves(element))
        else:
            found.append(element)
    return found


def _conjunctions(formula: sp.Basic) -> list[list[sp.Basic]] | None:
    """The formula in disjunctive normal form, as the relations of each conjunction, or
    None if one of them is no relation (a Boolean variable)."""
    if formula is sp.true:
        return [[]]
    if formula is sp.false:
        return []
    if isinstance(formula, Relational):
        return [[formula]]
    # A solution's equations in their order are a conjunction like any other: `v AND
    # SOLVE(...)` joins them with more.
    formula = formula.replace(
        lambda found: isinstance(found, InOrder), lambda found: sp.And(*found.args)
    )
    try:
        normal = sp.to_dnf(formula)
    except Exception:
        return None
    found = []
    for disjunct in disjuncts_of(normal):
        if disjunct is sp.true:
            return [[]]
        if disjunct is sp.false:
            continue
        literals = []
        # Solved in the order of their sort keys, the operands give the same elimination
        # however the conjunction was built.
        for literal in sorted(conjuncts_of(disjunct), key=sp.default_sort_key):
            if isinstance(literal, sp.Not) and isinstance(literal.args[0], Relational):
                literal = literal.args[0].negated
            if not isinstance(literal, Relational):
                return None
            literals.append(literal)
        found.append(literals)
    return found


#: How many conjunctions the values of its conditions may split one into, beyond which
#: a condition stays as it is.
_MOST_SPLIT = 64


def _conditions_written(
    conjunctions: list[list[sp.Basic]],
    symbols: tuple[sp.Symbol, ...],
    context: Context,
    decide: Decider,
) -> list[list[sp.Basic]]:
    """The conjunctions with their conditions on the parameters, the relations in none
    of the variables, rewritten, and the values those conditions fix put into the
    other relations.

    A condition is rearranged as a relation below the top level is (see
    `pipeline._rearranged`), keeping the form it was written in: `2*a = 2*b` is `a =
    b`, `2*a > 4` is `a > 2`, and `a^2 = b` and `a*b = 0` stay, as in Derive 6.10. An
    equation in one parameter is solved for its values, where they can be listed exactly
    (see `solving.parameter_values`): `a^2 = 2` is `a = -SQRT(2) OR a = SQRT(2)`, and
    `#e^a = 2` is `a = LN(2)`; a periodic one is not, though `3*SIN(2*t) = 0` is `SIN(2*t)
    = 0`. A condition with several values splits its conjunction into one for each, and
    one that can't hold drops it.

    Derive 6.10 solves `a^2 = 2` so, but leaves `#e^a = 2` as written: `SOLVE(x = 1 OR
    #e^a = 2, x)` is `#e^a = 2 OR x = 1`. Rederive gives `x = 1 OR a = LN(2)`, the one
    real value at which `#e^a = 2` holds, as Derive's own `SOLVE(#e^a = 2, a)` finds:
    a condition in one parameter is solved whatever its function, where Derive's
    choice of which to solve follows no rule found.

    A condition `a = c`, `c` a number, fixes the parameter, and `c` is put for it in the
    other relations of the conjunction, as in Derive 6.10: `x^2 = a AND a = 4` is solved
    as `x^2 = 4 AND a = 4`, and `x = a + b AND a = 1 AND b = 2` as `x = 3 AND a = 1 AND b
    = 2`. A conjunction whose conditions are then false is dropped.

    Derive 6.10 gives `[]` for `SOLUTIONS(x^2 = a AND a = 4, x)`. Rederive gives `[IF(a =
    4, 2), IF(a = 4, -2)]`, as it lists the solutions of `SOLUTIONS(x^2 = 4 AND a = b, x)`
    under their condition: `[]` is wrong when `a = 4`, and says that no solution was
    found. That rule is the maintainer's decision, made after reviewing Derive's answer
    for `a = b` (see `_conditional_rows`); Derive's answer for `a = 4` was not reviewed
    separately.
    """
    written: list[list[sp.Basic]] = []
    for relations in conjunctions:
        choices: list[list[sp.Basic]] = [[]]
        for relation in relations:
            options = (
                [[relation]]
                if relation.has(*symbols)
                else _condition_options(relation, context, decide)
            )
            if len(choices) * len(options) > _MOST_SPLIT:
                options = [[relation]]
            choices = [chosen + option for chosen in choices for option in options]
        for chosen in choices:
            fixed = _fixed_put(chosen, symbols, decide)
            if fixed is not None and fixed not in written:
                written.append(fixed)
    return written


def _condition_options(
    relation: sp.Basic, context: Context, decide: Decider
) -> list[list[sp.Basic]]:
    """A condition on the parameters, rewritten as `_conditions_written` says, as the
    conjunctions of relations it is the disjunction of: `[]` where it can't hold, and
    `[[]]` where it always does."""
    try:
        rewritten = decide(relation)
    except Exception:
        return [[relation]]
    if rewritten is sp.true:
        return [[]]
    if rewritten is sp.false:
        return []
    options: list[list[sp.Basic]] = []
    for disjunct in disjuncts_of(rewritten):
        parts = list(conjuncts_of(disjunct))
        if not all(isinstance(part, Relational) for part in parts):
            return [[relation]]
        if len(parts) == 1 and isinstance(parts[0], sp.Equality):
            (equation,) = parts
            symbols = equation.free_symbols
            if len(symbols) == 1:
                (parameter,) = symbols
                if equation.lhs != parameter or equation.rhs.has(parameter):
                    values = parameter_values(
                        equation.lhs - equation.rhs, parameter, context
                    )
                    if values is not None:
                        options.extend(
                            [_equated(parameter, value, context)] for value in values
                        )
                        continue
        options.append(parts)
    return options


def _fixed_put(
    relations: list[sp.Basic], symbols: tuple[sp.Symbol, ...], decide: Decider
) -> list[sp.Basic] | None:
    """A conjunction with the number each condition `a = c` fixes a parameter to put
    for it in the other relations, or None if a condition is then false."""
    fixed: dict[sp.Symbol, sp.Basic] = {}
    fixing = []
    for relation in relations:
        if (
            _fixes(relation)
            and not relation.has(*symbols)
            and relation.lhs not in fixed
        ):
            fixed[relation.lhs] = relation.rhs
            fixing.append(relation)
    if not fixed:
        return relations
    put = []
    for relation in relations:
        if relation in fixing or not relation.free_symbols & fixed.keys():
            put.append(relation)
            continue
        try:
            # Built unevaluated: sympy would decide `x^2 = -4` false for a real `x`,
            # though the equation has the solutions `x = -2*#i` and `x = 2*#i`.
            replaced = relation.func(
                *(side.xreplace(fixed) for side in relation.args), evaluate=False
            )
            if not replaced.has(*symbols):
                replaced = decide(replaced)
        except Exception:
            put.append(relation)
            continue
        if replaced is sp.false:
            return None
        if replaced is sp.true:
            continue
        if not isinstance(replaced, Relational):
            replaced = relation
        put.append(replaced)
    return put


def _named(formula: sp.Basic, context: Context) -> tuple[str, ...]:
    """The variables of `formula` in the variable order, for the one-argument form."""
    names = {
        symbol.name
        for symbol in formula.free_symbols
        if type(symbol) is sp.Symbol
    }
    return main_order(names, context.order)


# -- what was found ---------------------------------------------------------------


@dataclass
class _Found:
    """The solutions of a problem, in a form each function writes its own way."""

    #: Every value of the variables is a solution.
    everything: bool = False
    #: The explicit solutions, one value per variable; a free value is a minted
    #: constant.
    rows: list[tuple[sp.Basic, ...]] = field(default_factory=list)
    #: Disjuncts that are no explicit solution: intervals, unsolved relations,
    #: conditions on parameters, reduced systems, and solutions that hold under
    #: conditions on the parameters.
    others: list[sp.Basic | _Branch] = field(default_factory=list)
    #: Whether a disjunct holds an interval of values, which no vector of values lists.
    intervals: bool = False
    #: The constants minted for this answer.
    minted: frozenset[sp.Symbol] = frozenset()
    #: The constants that stand for every value, when the solver minted them.
    arbitrary: tuple[sp.Symbol, ...] = ()
    #: The system each solution with free values was found from, as the conjunction of
    #: its relations, for `SOLVE`'s reduced form.
    reduced: dict[tuple[sp.Basic, ...], sp.Basic] = field(default_factory=dict)

    def merge(self, other: _Found) -> None:
        self.everything = self.everything or other.everything
        for row in other.rows:
            if row not in self.rows:
                self.rows.append(row)
        for part in other.others:
            if isinstance(part, _Branch):
                same = next(
                    (
                        mine
                        for mine in self.others
                        if isinstance(mine, _Branch)
                        and mine.conditions == part.conditions
                    ),
                    None,
                )
                if same is not None:
                    # Solutions under the same conditions are one branch, in the order
                    # of solutions, whichever conjunction they come from.
                    same.found.merge(part.found)
                    same.found.rows = listed_in_order(same.found.rows)
                    continue
            if part not in self.others:
                self.others.append(part)
        self.intervals = self.intervals or other.intervals
        self.minted = self.minted | other.minted
        self.arbitrary = self.arbitrary or other.arbitrary
        self.reduced.update(other.reduced)


@dataclass
class _Branch:
    """Solutions that hold where conditions on the parameters do: `x^2 = 4 AND a = b`
    solved for `x` is the solutions of `x^2 = 4` under `a = b`. They are kept apart from
    their conditions so that they are bounded, polished and written as the same
    solutions without the conditions are, and so that the answer states the conditions
    once."""

    conditions: tuple[sp.Basic, ...]
    found: _Found


def _solve_all(
    conjunctions: list[list[sp.Basic]],
    symbols: tuple[sp.Symbol, ...],
    context: Context,
    divisors: Sequence[sp.Basic],
    real: bool,
    listing: bool,
    ordered: bool = True,
) -> _Found:
    """Each conjunction solved for `symbols`, the answers joined. `listing` is for
    `SOLUTIONS`, which solves a single equation in several variables as a system rather
    than factor by factor, and keeps the constants it mints. `ordered` puts the
    solutions in the order of `SOLUTIONS` (see `solving.listed_in_order`). A solve in an
    interval puts them in that order once they are bounded (see `_in_order`), and skips
    it here, as there may be thousands of them."""
    found = _Found()
    names = tuple(symbol.name for symbol in symbols)
    for relations in conjunctions:
        conditions = [
            relation for relation in relations if not relation.has(*symbols)
        ]
        truths = [_truth(condition) for condition in conditions]
        if sp.false in truths:
            continue
        conditions = [
            condition
            for condition, truth in zip(conditions, truths, strict=True)
            if truth is not sp.true
        ]
        if conditions and len(conditions) == len(relations):
            # Every value is a solution where the conditions hold.
            found.merge(
                _Found(others=[_Branch(tuple(conditions), _Found(everything=True))])
            )
            continue
        if conditions and len(conditions) < len(relations):
            found.merge(
                _conditioned(
                    [relation for relation in relations if relation not in conditions],
                    conditions,
                    symbols,
                    context,
                    divisors,
                    real,
                    listing,
                )
            )
            continue
        if not relations:
            found.everything = True
            continue
        if len(symbols) > 1 and all(
            isinstance(relation, sp.Unequality) for relation in relations
        ):
            # Inequations in several variables are no system to solve: they stay as
            # they are (see `_is_interval`).
            found.others.append(sp.And(*relations))
            continue
        if len(relations) == 1 and len(symbols) > 1 and not listing:
            found.merge(_single(relations[0], symbols, context, divisors, real))
            continue
        single = len(relations) == 1 and len(symbols) == 1
        problem = relations[0] if single else Vector(*relations)
        result = outcome(
            problem,
            context,
            names,
            None,
            divisors if single else (),
            real,
            commit=listing,
        )
        found.merge(
            _classified(result, symbols, relations, context, bool(conditions))
        )
    if len(symbols) == 1 and len(found.rows) > 1:
        # The families of the solutions of different conjunctions share an arbitrary
        # integer (see `solving.one_answer`), and may make up one family.
        values = merged_values([row[0] for row in found.rows])
        found.rows = [(value,) for value in values]
    if ordered or any(value.free_symbols for row in found.rows for value in row):
        found.rows = listed_in_order(found.rows)
    # The conjunctions come in no fixed order, so neither would the branches.
    places = [
        index for index, part in enumerate(found.others) if isinstance(part, _Branch)
    ]
    branches = _branch_order([found.others[index] for index in places])
    for index, branch in zip(places, branches, strict=True):
        found.others[index] = branch
    return found



def _branch_order(branches: list[_Branch]) -> list[_Branch]:
    """Solutions under conditions in a fixed order, the order of `SOLUTIONS` and of
    `SOLVE` (see `_in_disjunction_order`). Those under numbers given to the same
    parameters come first, the numbers in the order of `SOLUTIONS` (see
    `solving.listed_in_order`), so that `SOLVE(x^2 = a AND a^2 = 4, x)` has the
    solutions under `a = -2` before those under `a = 2`; the rest follow, sorted."""
    groups: dict[tuple[str, ...], dict[tuple[sp.Basic, ...], _Branch]] = {}
    rest = []
    for branch in branches:
        if all(_fixes(condition) for condition in branch.conditions):
            names = tuple(condition.lhs.name for condition in branch.conditions)
            values = tuple(condition.rhs for condition in branch.conditions)
            groups.setdefault(names, {})[values] = branch
        else:
            rest.append(branch)
    ordered = []
    for names in sorted(groups):
        group = groups[names]
        ordered.extend(group[values] for values in listed_in_order(list(group)))
    rest.sort(key=lambda branch: [sp.default_sort_key(c) for c in branch.conditions])
    return ordered + rest


def _fixes(condition: sp.Basic) -> bool:
    """Whether `condition` gives a parameter a number: `a = 4`."""
    return (
        isinstance(condition, sp.Equality)
        and type(condition.lhs) is sp.Symbol
        and isinstance(condition.rhs, sp.Expr)
        and not condition.rhs.free_symbols
        and not condition.rhs.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
    )


def _truth(relation: sp.Basic) -> sp.Basic | None:
    """The truth value of a relation in none of the variables where it is known, else
    None."""
    try:
        if isinstance(relation, sp.Equality):
            zero = (relation.lhs - relation.rhs).is_zero
            return None if zero is None else sp.true if zero else sp.false
        if isinstance(relation, Relational):
            value = relation.func(relation.lhs, relation.rhs)
            return value if isinstance(value, BooleanAtom) else None
    except Exception:
        return None
    return None


def _conditioned(
    relations: list[sp.Basic],
    conditions: list[sp.Basic],
    symbols: tuple[sp.Symbol, ...],
    context: Context,
    divisors: Sequence[sp.Basic],
    real: bool,
    listing: bool,
) -> _Found:
    """A conjunction with relations in none of the variables, `conditions`, solved: the
    other relations are solved, and each of their solutions holds where the conditions
    do. `2*y*COS(t) = 3*SIN(2*t) AND SIN(2*t) = 0` solved for `y` is `y = ... AND SIN(2*t)
    = 0`. The conditions are written as given; `SOLUTIONS` lists such a solution as
    `IF(conditions, value)`. A solution found under a condition of its own that the
    conditions imply is written without it, and one under a condition they contradict
    is dropped (see `solving.under_conditions`): `x^2 = a AND a > 0` solved for `x`
    over the reals is `(x = -SQRT(a) OR x = SQRT(a)) AND a > 0`."""
    inner = _solve_all([relations], symbols, context, divisors, real, listing)
    rows = []
    for row in inner.rows:
        values = tuple(under_conditions(value, conditions, context) for value in row)
        if None not in values and values not in rows:
            rows.append(values)
    inner.rows = rows
    found = _Found(minted=inner.minted)
    if inner.everything or inner.rows or inner.others:
        found.others.append(_Branch(tuple(conditions), inner))
    found.intervals = inner.intervals
    return found


def _single(
    relation: Relational,
    symbols: tuple[sp.Symbol, ...],
    context: Context,
    divisors: Sequence[sp.Basic],
    real: bool,
) -> _Found:
    """One relation solved for several variables, as `SOLVE` does it.

    An equation is solved factor by factor, each factor for the one listed variable in
    it: `2*x*(y^2 - b^2)` is `x = 0 OR y = -b OR y = b`. A factor in two of them is left
    as an equation, and one in none is a condition on the parameters. An inequality in
    several variables describes a region, so it is left as it is.
    """
    found = _Found()
    if not isinstance(relation, sp.Equality):
        found.others.append(relation)
        found.intervals = True
        return found
    residual = relation.lhs - relation.rhs
    try:
        numerator = sp.fraction(sp.together(residual))[0]
        coefficient, factors = sp.factor_list(numerator)
    except Exception:
        coefficient, factors = sp.S.One, [(residual, 1)]
    if coefficient.is_zero:
        found.everything = True
        return found
    conditions = None
    for factor, _ in factors:
        if factor.is_number:
            if factor.is_zero:
                found.everything = True
            continue
        present = [symbol for symbol in symbols if factor.has(symbol)]
        if not present:
            if conditions is None:
                conditions = parameter_conditions(residual, symbols, context, divisors)
                found.others.extend(conditions)
            continue
        if len(present) > 1:
            found.others.append(unsolved_equation(factor, context))
            continue
        (symbol,) = present
        result = outcome(
            sp.Eq(factor, 0, evaluate=False),
            context,
            (symbol.name,),
            None,
            divisors,
            real,
            commit=False,
        )
        part = _classified(result, (symbol,), [relation], context)
        if part.everything:
            found.everything = True
            continue
        found.others.extend(_equated(symbol, row[0], context) for row in part.rows)
        found.others.extend(part.others)
        found.intervals = found.intervals or part.intervals
    return found


def _classified(
    result: Outcome,
    symbols: tuple[sp.Symbol, ...],
    relations: list[sp.Basic],
    context: Context,
    free: bool = False,
) -> _Found:
    """The entries of a solve sorted into what each function writes. `free` says that
    the relations are in none of the variables, so that each entry in none of them is a
    condition under which every value is a solution: `a = b` solved for `x`."""
    found = _Found(minted=result.minted)
    names = [symbol.name for symbol in symbols]
    for entry in result.entries:
        if free and not isinstance(entry, BooleanAtom) and not entry.has(*symbols):
            parts = entry.args if isinstance(entry, Vector) else (entry,)
            found.others.append(_Branch(tuple(parts), _Found(everything=True)))
            continue
        row = _row(entry, names)
        if row is not None:
            # Every value is a solution only where each variable has a free value of its
            # own: `x = @1, y = @1, z = @1` is the line `x = y = z`.
            if all(result.is_arbitrary(value) for value in row) and len(set(row)) == len(
                row
            ):
                found.everything = True
                found.arbitrary = row
            else:
                if any(value.has(*result.minted) for value in row):
                    found.reduced[row] = sp.And(*relations)
                found.rows.append(row)
            continue
        branch = _conditional_entry(entry, symbols, result)
        if branch is not None:
            found.others.append(branch)
            continue
        if isinstance(entry, Vector):
            entry = InOrder(*entry.args)
        found.others.append(entry)
        if _is_interval(entry, names):
            found.intervals = True
    return found


def _row(entry: sp.Basic, names: list[str]) -> tuple[sp.Basic, ...] | None:
    """The values of an entry that solves for every variable in order, or None."""
    relations = list(entry.args) if isinstance(entry, Vector) else [entry]
    if len(relations) != len(names):
        return None
    values = []
    for relation, name in zip(relations, names, strict=True):
        if not isinstance(relation, sp.Equality):
            return None
        side = relation.lhs
        if not (isinstance(side, sp.Symbol) and side.name == name):
            return None
        if any(
            getattr(symbol, "name", None) in names
            for symbol in relation.rhs.free_symbols
        ):
            return None
        values.append(relation.rhs)
    return tuple(values)


def _conditional_entry(
    entry: sp.Basic, symbols: tuple[sp.Symbol, ...], result: Outcome
) -> _Branch | None:
    """An entry of a system's solution that the solver found under conditions on the
    parameters, its values followed by the conditions, as `[x = a, a - b = 0]` for `[x =
    a, x = b]`, or None for any other entry. A solution with free values is left to
    `_conditioned_underdetermined`."""
    if not isinstance(entry, Vector) or len(entry.args) <= len(symbols):
        return None
    names = [symbol.name for symbol in symbols]
    row = _row(Vector(*entry.args[: len(symbols)]), names)
    conditions = entry.args[len(symbols) :]
    if row is None or any(value.has(*result.minted) for value in row):
        return None
    if any(
        not isinstance(condition, Relational) or condition.has(*symbols)
        for condition in conditions
    ):
        return None
    return _Branch(tuple(conditions), _Found(rows=[row]))


def _is_interval(entry: sp.Basic, names: list[str]) -> bool:
    """Whether an entry that solves nothing explicitly states a range of a variable: an
    inequality or a chain of them in a solve variable, or an inequation in the one
    variable (all values but some). An inequation in several variables that the solver
    left as it is is unsolved, and like any unsolved relation it is dropped."""
    excluded = sp.Equality if len(names) == 1 else (sp.Equality, sp.Unequality)
    for part in conjuncts_of(entry):
        if isinstance(part, Relational) and not isinstance(part, excluded):
            if any(
                getattr(symbol, "name", None) in names for symbol in part.free_symbols
            ):
                return True
    return False


def _equated(symbol: sp.Symbol, value: sp.Basic, context: Context) -> sp.Basic:
    """`symbol = value`, in normal form. Under `Angle := Degree`, the solution of a
    trigonometric equation may be an angle in degrees, which stays as it is."""
    if value.has(DEGREE):
        return sp.Eq(symbol, value, evaluate=False)
    family = family_written(value, context)
    if family is not None:
        return sp.Eq(symbol, family, evaluate=False)
    value = normal_form_in(value, context)
    coefficient, rest = value.as_coeff_Mul()
    if context.precision is not Precision.EXACT and coefficient != 1 and rest.is_Add:
        # Shown in digits, a number is distributed over a sum rather than kept as a
        # quotient of long integers: `t = -31.80084241*COS(s) - 96.14099856`.
        value = sp.Add(*(coefficient * term for term in rest.args))
    return sp.Eq(symbol, value, evaluate=False)


def _string_variables(
    args: Sequence[sp.Basic],
) -> tuple[Sequence[sp.Basic], dict[sp.Symbol, StringLiteral]]:
    """The arguments with each string the variables argument names, `"a"` in
    `SOLVE("a" + 1 = 0, "a")`, made a variable, and the strings by those variables.

    A string is a variable Derive solves for: RationalApproximation's `PADE` names the
    unknown coefficients by strings. Each becomes a symbol no name can spell, and
    `_restored` puts the strings back into the answer.
    """
    if len(args) < 2:
        return args, {}
    strings = {
        found
        for found in sp.preorder_traversal(args[1])
        if isinstance(found, StringLiteral)
    }
    if not strings:
        return args, {}
    symbols = {string: sp.Symbol(f'"{string.name}"') for string in strings}
    replaced = [
        argument.xreplace(symbols) if isinstance(argument, sp.Basic) else argument
        for argument in args
    ]
    return replaced, {symbol: string for string, symbol in symbols.items()}


def _restored(
    answer: sp.Basic | None, strings: dict[sp.Symbol, StringLiteral]
) -> sp.Basic | None:
    """`answer` with the strings `_string_variables` made variables put back."""
    if answer is None or not strings:
        return answer
    return answer.xreplace(strings)


# -- complex values -------------------------------------------------------------


def complex_written(
    answer: sp.Basic | None, write: Callable[[sp.Basic], sp.Basic]
) -> sp.Basic | None:
    """`answer` of soLve, `SOLVE` or `SOLUTIONS` with each value in it that holds a
    complex number written by `write` (see the module's docstring). A value under a
    condition is written with its condition."""
    if isinstance(answer, Vector | sp.And | sp.Or):
        parts = [complex_written(part, write) for part in answer.args]
        if all(new is old for new, old in zip(parts, answer.args, strict=True)):
            return answer
        return answer.func(*parts)
    if isinstance(answer, sp.Equality) and isinstance(answer.lhs, sp.Symbol):
        value = complex_written(answer.rhs, write)
        if value is answer.rhs:
            return answer
        return sp.Eq(answer.lhs, value, evaluate=False)
    if isinstance(answer, sp.Expr) and _holds_complex_number(answer):
        return write(answer)
    return answer


def _holds_complex_number(value: sp.Expr) -> bool:
    """Whether a number that is not real, `#i` or a root of a negative number, stands
    in `value`."""
    return any(
        isinstance(part, sp.Expr)
        and part.is_number
        and part.is_extended_real is False
        for part in sp.preorder_traversal(value)
    )


# -- SOLVE ----------------------------------------------------------------------


def solve_head(
    args: Sequence[sp.Basic],
    divisors: Sequence[sp.Basic],
    context: Context,
    decide: Decider,
    vector: bool,
) -> sp.Basic | None:
    """`SOLVE(u)`, `SOLVE(u, x)`, `SOLVE(u, x, domain)` and `SOLVE(u, x, a, b)`, or None
    for a call of no such form, which stays as written.

    `vector` says the first argument was written as a vector, which makes the answer a
    vector of the disjuncts. `decide` gives the truth value of a relation without
    variables.
    """
    args, strings = _string_variables(args)
    return _restored(_solved(args, divisors, context, decide, vector), strings)


def _solved(
    args: Sequence[sp.Basic],
    divisors: Sequence[sp.Basic],
    context: Context,
    decide: Decider,
    vector: bool,
) -> sp.Basic | None:
    """`solve_head` with the variables symbols."""
    call = _read(args, one=True)
    if call is None:
        return None
    formula = _formula(call.target)
    if formula is None:
        return None
    names = call.names or _named(formula, context)
    if not names:
        decided = decide(formula)
        if not vector:
            return decided
        return Vector() if decided is sp.false else Vector(decided)
    conjunctions = _conjunctions(formula)
    if conjunctions is None:
        return None
    symbols = _symbols(formula, names)
    conjunctions = _conditions_written(conjunctions, symbols, context, decide)
    interval = _in_an_interval(call, conjunctions, symbols)
    with _within(call, symbols) as region, one_answer(context, formula):
        found = _solve_all(
            conjunctions, symbols, context, divisors, _real(call), False, not interval
        )
    _polish(found, decide)
    if call.bounds is not None:
        found = _bounded(found, symbols, call.bounds, context, call.real, region)
    _possible(found, symbols, decide)
    if interval:
        _in_order(found)
    _joined(found, symbols, context)
    if context.angle is Angle.DEGREE and formula.has(TrigonometricFunction):
        # The angles of a trigonometric equation are shown in degrees.
        _in_degrees(found)
    disjuncts = _disjuncts(found, symbols, context)
    if vector:
        return Vector(*(_conjoined(*disjunct) for disjunct in disjuncts))
    if disjuncts == [(sp.true, ())]:
        return sp.true
    return _either(_disjuncts(found, symbols, context, arranged=True))


def _in_an_interval(
    call: _Call, conjunctions: list[list[sp.Basic]], symbols: tuple[sp.Symbol, ...]
) -> bool:
    """Whether the solutions of the one variable are sought in an interval: that of the
    bounds of `SOLVE(u, x, a, b)`, other than the whole line, or one that inequalities
    in every conjunction confine the variable to, as in `SIN(x) = 1/2 AND -3 < x <= 10`
    (see `solving._bounds_read`)."""
    if len(symbols) != 1:
        return False
    if call.bounds is not None:
        return call.bounds != (-sp.oo, sp.oo)
    (symbol,) = symbols
    relations = [
        tuple(relation for relation in conjunction if relation.has(symbol))
        for conjunction in conjunctions
    ]
    relations = [conjunction for conjunction in relations if conjunction]
    return bool(relations) and all(
        _bounds_read(conjunction, symbol) is not None for conjunction in relations
    )


def _in_order(found: _Found) -> None:
    """Put the values of the one variable in `found` in the order of `SOLUTIONS` (see
    `solving.listed_in_order`), those under conditions on the parameters too, for a
    solve in an interval, once they are bounded: `SOLVE(TAN(x) = 1, x, -3, 10)` is `x =
    -3*pi/4 OR x = pi/4 OR x = 5*pi/4 OR x = 9*pi/4`."""
    found.rows = listed_in_order(found.rows)
    for part in found.others:
        if isinstance(part, _Branch):
            _in_order(part.found)


def _joined(found: _Found, symbols: tuple[sp.Symbol, ...], context: Context) -> None:
    """Join the ranges of the one variable that contain or overlap one another, in the
    place of the first of them (see `merged_ranges`), and take in the values of it
    that lie in them or at their open ends (see `absorbed_points`)."""
    if len(symbols) != 1:
        return
    names = [symbols[0].name]
    places = [
        index
        for index, part in enumerate(found.others)
        if not isinstance(part, _Branch) and _is_interval(part, names)
    ]
    merged = merged_ranges(
        [found.others[index] for index in places], symbols[0], context
    )
    if merged is not None:
        others = [
            part for index, part in enumerate(found.others) if index not in places
        ]
        others[places[0] : places[0]] = merged
        found.others = others
        places = list(range(places[0], places[0] + len(merged)))
    if not places or merged == (sp.true,):
        return
    taken = absorbed_points(
        [row[0] for row in found.rows if len(row) == 1],
        [found.others[index] for index in places],
        symbols[0],
        context,
    )
    if taken is None:
        return
    left, ranges = taken
    found.rows = [row for row in found.rows if len(row) != 1 or row[0] in left]
    others = [part for index, part in enumerate(found.others) if index not in places]
    others[places[0] : places[0]] = ranges
    found.others = others


def _conjoined(solution: sp.Basic, conditions: tuple[sp.Basic, ...]) -> sp.Basic:
    """A solution and the conditions under which it holds, as one conjunction, the
    solution's relations in their order."""
    relations = solution.args if isinstance(solution, sp.And) else (solution,)
    return InOrder(*relations, *conditions)


def _either(disjuncts: list[tuple[sp.Basic, tuple[sp.Basic, ...]]]) -> sp.Basic:
    """The disjunction of the solutions, in their order, each run of solutions under the
    same conditions written with the conditions once: `(x = -2 OR x = 2) AND a = b`."""
    # Derive 6.10 sorts the relations of this disjunction: `SOLVE(x^2 > 4 OR a = b, x)` is
    # `a = b OR x < -2 OR x > 2`, its equations before its orderings and other left sides
    # before `x`. Rederive keeps the solutions in their order, with their conditions after
    # them, for the reasons given where `Written` keeps the order of AND and OR
    # (to_sympy.py). This departure is the maintainer's decision, made after reviewing
    # Derive's answer; don't change it to follow Derive without asking.
    #
    # Derive 6.10 writes the conditions with each solution: `SOLVE(x^2 = a AND a = 4, x)`
    # is `(x = -2 AND a = 4) OR (x = 2 AND a = 4)`, and `SOLVE(x^2 > 4 AND a = b, x)`
    # likewise. Rederive states them once for a run of solutions under the same
    # conditions, `(x = -2 OR x = 2) AND a = 4`, as it does for `SOLVE(x^2 = 4 AND a > 0,
    # x)`: the same statement, written shorter, and Derive's form would only repeat the
    # conditions in the order this departure already keeps. Likewise Derive pairs each
    # solution with each value of a condition, giving four disjuncts for `SOLVE(x^2 = 4
    # AND a^2 = 2, x)`, where Rederive writes `(x = -2 OR x = 2) AND a = -SQRT(2) OR (x =
    # -2 OR x = 2) AND a = SQRT(2)`. This departure is the maintainer's decision, made
    # after reviewing Derive's answer; don't change it to follow Derive without asking.
    written = []
    for conditions, run in itertools.groupby(disjuncts, key=lambda pair: pair[1]):
        solutions = [solution for solution, _ in run]
        if conditions and len(solutions) > 1:
            written.append(InOrder(InOrderOr(*solutions), *conditions))
        else:
            written.extend(_conjoined(solution, conditions) for solution in solutions)
    return InOrderOr(*written)


def _polish(found: _Found, simplified: Decider) -> None:
    """Simplify the values of the solutions of a system that hold a root of a quotient
    with a variable denominator, or a quotient with a root in its variable denominator,
    where that makes them no larger.

    Substituting into the other equations of a system leaves such roots as one radical
    of an expanded quotient, `SQRT(P/(r1 - r2)^2)`, which Simplify writes with the
    denominator taken out and the radicand factored: `SQRT(Q)/ABS(r1 - r2)`. Solving
    for one variable and substituting leaves quotients of sums of roots, which Simplify
    may rationalize and cancel.
    """
    for index, row in enumerate(found.rows):
        if len(row) < 2 or row in found.reduced:
            continue
        polished = tuple(
            _simpler(value, simplified)
            if _root_of_quotient(value) or _quotient_over_root(value)
            else value
            for value in row
        )
        if polished != row and polished not in found.rows:
            found.rows[index] = polished
    for part in found.others:
        if isinstance(part, _Branch):
            _polish(part.found, simplified)


def _in_degrees(found: _Found) -> None:
    """Write the angles of the solutions in degrees, as `Angle := Degree` asks."""
    found.rows = [tuple(in_degrees(value) for value in row) for row in found.rows]
    for part in found.others:
        if isinstance(part, _Branch):
            _in_degrees(part.found)


def _root_of_quotient(value: sp.Basic) -> bool:
    return any(
        power.exp.is_Rational
        and not power.exp.is_Integer
        and sp.fraction(sp.together(power.base))[1].free_symbols
        for power in value.atoms(sp.Pow)
    )


def _quotient_over_root(value: sp.Basic) -> bool:
    if not isinstance(value, sp.Expr):
        return False
    denominator = sp.fraction(sp.together(value))[1]
    return bool(denominator.free_symbols) and any(
        power.exp.is_Rational and not power.exp.is_Integer and not power.base.is_number
        for power in denominator.atoms(sp.Pow)
    )


def _simpler(value: sp.Basic, simplified: Decider) -> sp.Basic:
    try:
        candidate = simplified(value)
    except Exception:
        return value
    if not isinstance(candidate, sp.Expr) or candidate.has(sp.nan, sp.zoo):
        return value
    return candidate if sp.count_ops(candidate) <= sp.count_ops(value) else value


def _symbols(formula: sp.Basic, names: Sequence[str]) -> tuple[sp.Symbol, ...]:
    """The variables named, as the symbols the formula holds, so their declarations
    count."""
    held = {
        symbol.name: symbol
        for symbol in formula.free_symbols
        if type(symbol) is sp.Symbol
    }
    return tuple(held.get(name, sp.Symbol(name)) for name in names)


type _Disjunct = tuple[sp.Basic, tuple[sp.Basic, ...]]

#: The kinds of disjunct `SOLVE` writes, in the order it writes them: equations left
#: unsolved and solutions under conditions (`_BRANCH`), explicit solutions, ranges, and
#: conditions on the parameters under which every value is a solution.
_OTHER, _POINT, _RANGE, _CONDITION, _BRANCH = range(5)


def _disjuncts(
    found: _Found,
    symbols: tuple[sp.Symbol, ...],
    context: Context,
    arranged: bool = False,
) -> list[_Disjunct]:
    """What `SOLVE` writes for `found`, one disjunct each, as the solution and the
    conditions on the parameters it holds under: `[(true, ())]` for everything.

    They come in the order they were found, the order of `SOLUTIONS` and of the vector
    form, or `arranged` in the order of the disjunction (see `_in_disjunction_order`).
    """
    if found.everything:
        return [(sp.true, ())]
    blocks: list[tuple[int, list[_Disjunct]]] = []
    reduced_done: list[sp.Basic] = []
    for row in found.rows:
        if any(value.has(*found.minted) for value in row):
            written = _underdetermined(row, symbols, found, context, reduced_done)
            if written is None:
                continue
            if written is sp.true:
                return [(sp.true, ())]
        elif len(row) == 1:
            written = _equated(symbols[0], row[0], context)
        else:
            written = InOrder(
                *(
                    _equated(symbol, value, context)
                    for symbol, value in zip(symbols, row, strict=True)
                )
            )
        blocks.append((_POINT, [(written, ())]))
    rows = len(blocks)
    for part in found.others:
        if isinstance(part, _Branch):
            inner = _disjuncts(part.found, symbols, context, arranged)
            # Where every value is a solution, the branch is its conditions alone.
            kind = _CONDITION if inner == [(sp.true, ())] else _BRANCH
            conditioned = [
                (solution, (*conditions, *part.conditions))
                for solution, conditions in inner
            ]
            blocks.append((kind, conditioned))
            continue
        if part is sp.true:
            return [(sp.true, ())]
        part = _conditioned_underdetermined(part, symbols, found, context)
        if part is not sp.false:
            blocks.append((_kind(part, symbols), [(part, ())]))
    ordered = (
        _in_disjunction_order(blocks, symbols, rows)
        if arranged
        else [block for _, block in blocks]
    )
    disjuncts: list[_Disjunct] = []
    for block in ordered:
        for disjunct in block:
            if disjunct not in disjuncts:
                disjuncts.append(disjunct)
    return disjuncts


def _kind(part: sp.Basic, symbols: tuple[sp.Symbol, ...]) -> int:
    """Which kind of disjunct `part`, no explicit solution of `found.rows`, is: a
    condition in none of the variables, a range, an explicit solution in some of the
    variables (`yo = b` solving `2*xo*(yo^2 - b^2)` for `xo` and `yo`), possibly under
    conditions, or another relation, as an equation left unsolved."""
    if not part.has(*symbols):
        return _CONDITION
    if _is_interval(part, [symbol.name for symbol in symbols]):
        return _RANGE
    relations = conjuncts_of(part)
    if all(
        not relation.has(*symbols)
        or (
            isinstance(relation, sp.Equality)
            and relation.lhs in symbols
            and not relation.rhs.has(*symbols)
        )
        for relation in relations
    ):
        return _POINT
    return _OTHER


def _in_disjunction_order(
    blocks: list[tuple[int, list[_Disjunct]]], symbols: tuple[sp.Symbol, ...], rows: int
) -> list[list[_Disjunct]]:
    """The disjuncts, in blocks of their kinds, in the order of `SOLVE`'s disjunction:
    the kinds from `_OTHER` to `_CONDITION`. The first `rows` blocks are the explicit
    solutions of `found.rows`, already in order.

    The explicit solutions come in the order of `SOLUTIONS`, `x = 2 + #i OR x = 2 - #i`,
    and with several variables those of the first variable first, the solutions of a
    variable alone in the order of its values: `2*xo*(yo^2 - b^2)` solved for `xo` and
    `yo` is `xo = 0 OR yo = -b OR yo = b`. The solutions under conditions come before
    them, in the order of `SOLUTIONS` too, and the equations left unsolved, back to
    front as Derive 6 writes them: `7*p^(17/10) - 225000*p^(2/5) = 2625000 OR p = ...`
    (DUG worksheet 13/flat_function.dfw). The ranges go along the real line, `x < -4 OR
    -2 < x < 1 OR x > 3`, as the 6.1 online help has `SOLVE(ABS(ABS(2*x + 1) - 5) > 2,
    x)`. The conditions on the parameters come last, in a fixed order: `Ieff =
    -SQRT(2)*Imax/2 OR Ieff = SQRT(2)*Imax/2 OR R = 0 OR T = 0` (14/scheuer3.dfw) and `c
    = -1 OR t = -5 OR t = 0` (77/A Wronskian calculation question.dfw), as Derive 6.10
    saved them.
    """
    of_kind: dict[int, list[list[_Disjunct]]] = {kind: [] for kind in range(4)}
    others: list[tuple[int, list[_Disjunct]]] = []
    for kind, block in blocks[rows:]:
        if kind in (_OTHER, _BRANCH):
            others.append((kind, block))
        else:
            of_kind[kind].append(block)
    # The unsolved equations back to front, the solutions under conditions in their
    # order in the places those take.
    branches = iter([block for kind, block in others if kind == _BRANCH])
    first = [
        next(branches) if kind == _BRANCH else block for kind, block in reversed(others)
    ]
    points = sorted(
        [*(block for _, block in blocks[:rows]), *_by_value(of_kind[_POINT], symbols)],
        key=lambda block: _lead(block[0][0], symbols),
    )
    conditions = sorted(
        of_kind[_CONDITION],
        key=lambda block: [
            sp.default_sort_key(_conjoined(*disjunct)) for disjunct in block
        ],
    )
    ranges = _along_the_line(of_kind[_RANGE], symbols)
    return [*first, *points, *ranges, *conditions]


def _by_value(
    blocks: list[list[_Disjunct]], symbols: tuple[sp.Symbol, ...]
) -> list[list[_Disjunct]]:
    """Explicit solutions other than the rows of `found`, by the first variable they
    solve for, those of a variable alone, `yo = b`, in the order of its values (see
    `solving.listed_in_order`), before the others, which keep their order."""
    values: dict[int, sp.Basic] = {}
    for index, block in enumerate(blocks):
        (solution, conditions), *rest = block
        if (
            not rest
            and not conditions
            and isinstance(solution, sp.Equality)
            and solution.lhs in symbols
        ):
            values[index] = solution.rhs
    places: dict[int, int] = {}
    for lead in range(len(symbols)):
        mine = [
            index for index in values if _lead(blocks[index][0][0], symbols) == lead
        ]
        ordered = listed_in_order([(values[index],) for index in mine])
        place = {row[0]: position for position, row in enumerate(ordered)}
        places.update({index: place[values[index]] for index in mine})
    keys = {
        index: (_lead(block[0][0], symbols), index not in places, places.get(index, 0))
        for index, block in enumerate(blocks)
    }
    return [blocks[index] for index in sorted(keys, key=keys.__getitem__)]


def _along_the_line(
    ranges: list[list[_Disjunct]], symbols: tuple[sp.Symbol, ...]
) -> list[list[_Disjunct]]:
    """Ranges of one variable in the order of their lower ends, those of different
    conjunctions too: `x < 2 OR x > 5/2`. Ranges with an end that is no real number
    stay in the order they were found, in which an inequality's own come already."""
    if len(symbols) != 1:
        return ranges
    ends = [_lower_end(block, symbols[0]) for block in ranges]
    if any(end is None for end in ends):
        return ranges
    try:
        places = sorted(range(len(ranges)), key=lambda index: ends[index])
    except TypeError:
        return ranges
    return [ranges[index] for index in places]


def _lower_end(block: list[_Disjunct], symbol: sp.Symbol) -> sp.Basic | None:
    """The lower end of a range of `symbol` with real number ends, `-inf` for one
    unbounded below, or None for any other block."""
    if len(block) != 1 or block[0][1]:
        return None
    end: sp.Basic = -sp.oo
    for relation in conjuncts_of(block[0][0]):
        if not isinstance(relation, Relational):
            return None
        if relation.rhs == symbol:
            relation = relation.reversed
        if relation.lhs != symbol:
            return None
        if relation.rhs.free_symbols or relation.rhs.is_extended_real is not True:
            return None
        if isinstance(relation, (sp.StrictGreaterThan, sp.GreaterThan)):
            end = relation.rhs
    return end


def _lead(solution: sp.Basic, symbols: tuple[sp.Symbol, ...]) -> int:
    """The place in `symbols` of the first variable `solution` solves for."""
    first = solution.args[0] if isinstance(solution, sp.And) else solution
    return next(
        (index for index, symbol in enumerate(symbols) if first.has(symbol)),
        len(symbols),
    )


def _underdetermined(
    row: tuple[sp.Basic, ...],
    symbols: tuple[sp.Symbol, ...],
    found: _Found,
    context: Context,
    done: list[sp.Basic],
) -> sp.Basic | None:
    """A solution with free values, as `SOLVE` writes it: a linear system reduced to
    row echelon form, otherwise the solution with each free value named by its
    variable again. None if its system is already written."""
    relations = found.reduced.get(row)
    if relations is not None:
        if relations in done:
            return None
        echelon = _echelon(list(conjuncts_of(relations)), symbols, context)
        if echelon is not None:
            done.append(relations)
            return echelon
    equations = _named_free_values(row, symbols, found, context)
    return InOrder(*equations)


def _named_free_values(
    row: tuple[sp.Basic, ...],
    symbols: tuple[sp.Symbol, ...],
    found: _Found,
    context: Context,
) -> list[sp.Basic]:
    """The equations of a solution with free values, each free value named by the first
    variable it is the value of: `x = @1, y = @1, z = 1 - 2*@1` is `y = x AND z = 1 -
    2*x`."""
    named: dict[sp.Basic, sp.Symbol] = {}
    for symbol, value in zip(symbols, row, strict=True):
        if value in found.minted:
            named.setdefault(value, symbol)
    return [
        _equated(symbol, value.xreplace(named), context)
        for symbol, value in zip(symbols, row, strict=True)
        if named.get(value) != symbol
    ]


def _conditioned_underdetermined(
    part: sp.Basic,
    symbols: tuple[sp.Symbol, ...],
    found: _Found,
    context: Context,
) -> sp.Basic:
    """A solution with free values under conditions on the parameters, as `SOLVE`
    writes it: the solution as `_underdetermined` writes one, then the conditions. `x =
    @1 AND y = 1 - @1 AND k = 2` is `x + y = 1 AND k = 2`. Any other disjunct is
    returned as it is."""
    if not isinstance(part, sp.And) or not found.minted:
        return part
    values: dict[sp.Basic, sp.Basic] = {}
    conditions = []
    for relation in part.args:
        if not relation.has(*symbols):
            conditions.append(relation)
        elif (
            isinstance(relation, sp.Equality)
            and relation.lhs in symbols
            and relation.lhs not in values
            and not relation.rhs.has(*symbols)
        ):
            values[relation.lhs] = relation.rhs
        else:
            return part
    if len(values) != len(symbols) or not conditions:
        return part
    row = tuple(values[symbol] for symbol in symbols)
    if not any(value.has(*found.minted) for value in row):
        return part
    equations = _named_free_values(row, symbols, found, context)
    if any(equation.has(*found.minted) for equation in equations):
        return part
    written = _echelon(equations, symbols, context) if equations else None
    if written is None:
        return InOrder(*equations, *conditions)
    rows = written.args if isinstance(written, sp.And) else (written,)
    return InOrder(*rows, *conditions)


def _echelon(
    relations: list[sp.Basic], symbols: tuple[sp.Symbol, ...], context: Context
) -> sp.Basic | None:
    """A consistent underdetermined linear system as its reduced row echelon form, with
    the columns in the order of the variables, or None if it isn't linear or its form
    is not the same at every value of the parameters: dividing by a pivot such as `k -
    2` would leave the rows undefined at `k = 2`.

    Each row is written with its pivot variable first, then the terms in the free
    variables, and the rest on the right: `2*x + 6*y = 2 AND 3*x = 3 - 9*y` is `x + 3*y
    = 1`.
    """
    try:
        residuals = [relation.lhs - relation.rhs for relation in relations]
        matrix, right = sp.linear_eq_to_matrix(residuals, list(symbols))
        echelon, pivots = reduced_echelon(matrix.row_join(right), generic=False)
    except Exception:
        return None
    if len(symbols) in pivots:
        return None
    rows = []
    for index, pivot in enumerate(pivots):
        left = sum(
            (
                echelon[index, column] * symbol
                for column, symbol in enumerate(symbols)
                if column not in pivots or column == pivot
            ),
            sp.S.Zero,
        )
        value = echelon[index, len(symbols)]
        left = normal_form_in(sp.cancel(left), context)
        value = normal_form_in(value, context)
        rows.append(sp.Eq(left, value, evaluate=False))
    return InOrder(*rows)


def _within(
    call: _Call, symbols: tuple[sp.Symbol, ...]
) -> AbstractContextManager[Within | None]:
    """Where `call` has bounds on its one variable, the solve confined to them (see
    `solving.within`), so that a periodic equation gives its solutions in the bounds
    rather than its whole families; elsewhere nothing."""
    if call.bounds is None or len(symbols) != 1 or call.bounds == (-sp.oo, sp.oo):
        return nullcontext()
    return within(call.bounds)


def _real(call: _Call) -> bool:
    """Whether `call` asks for real solutions: by its domain, or by bounds that bound
    nothing, `-inf` and `inf`, which no solve within bounds confines (see `_within`),
    so that a family with an imaginary step gives its one real member, `#e^x = 2` the
    solution `LN(2)`."""
    return call.real or call.bounds == (-sp.oo, sp.oo)


def _bounded(
    found: _Found,
    symbols: tuple[sp.Symbol, ...],
    bounds: tuple[sp.Basic, sp.Basic],
    context: Context,
    real: bool,
    region: Within | None = None,
) -> _Found:
    """`found` cut to the real solutions in `[a, b]`, each proved inside or outside
    exactly. A solution that is neither holds where it is inside: `x = SQRT(a) AND
    SQRT(a) <= 1`. Where every value is a solution, the solutions are every value in
    the bounds, `a <= x <= b`, and a range is cut to them: `x > 2` in `[0, 5]` is `2 <
    x <= 5`. A range that can't be cut exactly holds where it is inside them. Solutions
    under conditions on the parameters are cut as the same solutions without them
    are.

    In Approximate and Mixed precision an equation left unsolved is searched in the
    interval numerically, as `NSOLVE` would, unless the solve in `region` left it
    unsolved for having more solutions there than it lists.

    Derive 6.10 gives `x = -2 OR x = 2` for `SOLVE(x^2 = 4, x, 0, 10)`: in Exact mode it
    ignores the bounds. Rederive gives `x = 2`, the solutions within the bounds asked for,
    proved inside exactly; -2 is not in `[0, 10]`. With several variables the call stands
    (see `_read`), since Derive's help doesn't say which variable the bounds belong to.
    This departure is the maintainer's decision, made after reviewing Derive's answer;
    don't change it to follow Derive without asking.
    """
    low, high = bounds
    kept = _Found(minted=found.minted)
    if len(symbols) != 1:
        return found
    (symbol,) = symbols
    if found.everything:
        if bounds == (-sp.oo, sp.oo):
            return found
        # Every value in the bounds, of which each other solution found is one.
        everything = confined(None, symbol, bounds, context)
        if everything is None:
            everything = (InOrder(*between(symbol, bounds)),)
        _cut(kept, everything, symbol)
        return kept
    for row in found.rows:
        inside = _inside(row[0], low, high)
        (value,) = row
        if inside or (inside is None and not between(value, bounds)):
            # Between infinite bounds, a solution is in them where it is real, which
            # the solve over the reals has said.
            kept.rows.append(row)
        elif inside is None:
            kept.others.append(
                InOrder(_equated(symbol, value, context), *between(value, bounds))
            )
    for part in found.others:
        if isinstance(part, _Branch):
            inner = _bounded(part.found, symbols, bounds, context, real, region)
            if inner.rows or inner.others:
                kept.others.append(_Branch(part.conditions, inner))
                kept.intervals = kept.intervals or inner.intervals
            continue
        if (
            context.precision is not Precision.EXACT
            and _searchable(part, symbol)
            and (region is None or part not in region.unlisted)
        ):
            roots = numeric_roots(
                part.lhs - part.rhs, symbols[0], context, True, (low, high)
            )
            if roots is not None:
                kept.rows.extend((root,) for root in roots)
                continue
        if _is_interval(part, [symbol.name]) and solved_range(part, symbol):
            cut = confined(part, symbol, bounds, context)
            if cut is None:
                cut = (InOrder(*conjuncts_of(part), *between(symbol, bounds)),)
            _cut(kept, cut, symbol)
            continue
        kept.others.append(part)
        kept.intervals = kept.intervals or found.intervals
    return kept


def _possible(
    found: _Found,
    symbols: tuple[sp.Symbol, ...],
    decide: Decider,
    outer: tuple[sp.Basic, ...] = (),
) -> None:
    """Drop the solutions whose conditions on the parameters hold for no value of them,
    as Simplify decides them: `x = -SQRT(a)` inside `[1, 2]` needs `1 <= -SQRT(a)`,
    which no real `a` satisfies. `outer` are the conditions of the enclosing branches,
    which hold too."""
    kept: list[sp.Basic | _Branch] = []
    for part in found.others:
        if isinstance(part, _Branch):
            conditions = (*outer, *part.conditions)
            if _never(conditions, decide):
                continue
            _possible(part.found, symbols, decide, conditions)
            if not (part.found.everything or part.found.rows or part.found.others):
                continue
        else:
            conditions = (
                *outer,
                *(
                    relation
                    for relation in conjuncts_of(part)
                    if not relation.has(*symbols)
                ),
            )
            if len(conditions) > len(outer) and _never(conditions, decide):
                continue
        kept.append(part)
    found.others = kept


def _never(conditions: Sequence[sp.Basic], decide: Decider) -> bool:
    """Whether Simplify decides the conjunction of `conditions` false."""
    try:
        return decide(sp.And(*conditions)) is sp.false
    except Exception:
        return False


def _cut(kept: _Found, entries: Sequence[sp.Basic], symbol: sp.Symbol) -> None:
    """Add the entries of a range cut to bounds to `kept`: a value as a solution, a
    range as one that holds an interval."""
    for entry in entries:
        if isinstance(entry, sp.Equality) and entry.lhs == symbol:
            if (entry.rhs,) not in kept.rows:
                kept.rows.append((entry.rhs,))
        elif entry not in kept.others:
            kept.others.append(entry)
            kept.intervals = True


def _inside(value: sp.Basic, low: sp.Basic, high: sp.Basic) -> bool | None:
    """Whether `value` is real and in `[low, high]`, or None if that can't be decided
    exactly."""
    try:
        if value.is_extended_real is False:
            return False
        above = True if low is -sp.oo else (value - low).is_nonnegative
        below = True if high is sp.oo else (high - value).is_nonnegative
        if above is False or below is False:
            return False
        if above and below and value.is_extended_real:
            return True
        return None
    except Exception:
        return None


def _searchable(part: sp.Basic, symbol: sp.Symbol) -> bool:
    """Whether `part` is an equation in `symbol` alone, which a numeric search solves."""
    return isinstance(part, sp.Equality) and part.free_symbols == {symbol}


# -- SOLUTIONS ------------------------------------------------------------------


def solutions_head(
    args: Sequence[sp.Basic],
    divisors: Sequence[sp.Basic],
    context: Context,
    decide: Decider,
) -> sp.Basic | None:
    """`SOLUTIONS(u, x)` and its longer forms, or None for a call of no such form.

    With one variable the vector of its values, with a vector of variables the matrix
    of the solutions. A solution set holding an interval has no vector of values, so
    such a call stays as written, as does one with a relation left unsolved for having
    more solutions in the bounds than are listed.
    """
    args, strings = _string_variables(args)
    return _restored(_solutions(args, divisors, context, decide), strings)


def _solutions(
    args: Sequence[sp.Basic],
    divisors: Sequence[sp.Basic],
    context: Context,
    decide: Decider,
) -> sp.Basic | None:
    """`solutions_head` with the variables symbols."""
    call = _read(args, one=False)
    if call is None:
        return None
    formula = _formula(call.target)
    if formula is None:
        return None
    conjunctions = _conjunctions(formula)
    if conjunctions is None:
        return None
    symbols = _symbols(formula, call.names)
    if not (formula.free_symbols & set(symbols)) and not isinstance(
        formula, BooleanAtom
    ):
        # A formula in none of the variables is solved by every value of them where
        # it holds, so only one decided false has no solution.
        decided = decide(formula)
        if decided is sp.true:
            conjunctions = [[]]
        elif decided is sp.false:
            conjunctions = []
    conjunctions = _conditions_written(conjunctions, symbols, context, decide)
    interval = _in_an_interval(call, conjunctions, symbols)
    with (
        _within(call, symbols) as region,
        one_answer(context, formula),
        crowding() as record,
    ):
        found = _solve_all(
            conjunctions, symbols, context, divisors, _real(call), True, not interval
        )
    if record.crowded:
        # A relation with more solutions in the bounds than are listed is left
        # unsolved, and the vector of the others would read as all of them.
        return None
    _polish(found, decide)
    if call.bounds is not None:
        found = _bounded(found, symbols, call.bounds, context, call.real, region)
    _possible(found, symbols, decide)
    if interval:
        _in_order(found)
    # Derive 6.10 gives `[]` for `SOLUTIONS(x^2 < 4, x)` and for `SOLUTIONS(x^2 /= 4, x)`.
    # Rederive leaves each call as written: their solutions are intervals, which no vector
    # of values lists, and `[]` would say that there is no solution, though every `x`
    # between -2 and 2 is one. This departure is the maintainer's decision, made after
    # reviewing Derive's answers; don't change it to follow Derive without asking.
    if found.intervals:
        return None
    if found.everything:
        constants = found.arbitrary or tuple(arbitrary(context) for _ in symbols)
        row = Vector(*constants)
        return Vector(row) if call.listed else Vector(constants[0])
    found_rows = list(found.rows)
    for part in found.others:
        for row in _conditional_rows(part, symbols, context):
            if row not in found_rows:
                found_rows.append(row)
    rows = [Vector(*row) for row in found_rows]
    if call.listed:
        return Vector(*rows)
    return Vector(*(row[0] for row in found_rows))


def _conditional_rows(
    part: sp.Basic | _Branch, symbols: tuple[sp.Basic, ...], context: Context
) -> list[tuple[sp.Basic, ...]]:
    """The values of a disjunct that is no explicit solution but holds explicit ones
    under conditions on the parameters, each value `IF(condition, value)`, in the order
    `SOLUTIONS` lists them. Every value under conditions is arbitrary constants under
    them: `[IF(a = b, @1)]`.

    Derive 6.10 gives `[]` for `SOLUTIONS(x^2 = 4 AND a = b, x)` and for `SOLUTIONS(a =
    b, x)`. Rederive gives `[IF(a = b, 2), IF(a = b, -2)]` and `[IF(a = b, @1)]`. `[]` is
    wrong when `a = b`: then 2 and -2 solve the first, and every `x` the second. A program
    testing `DIM(SOLUTIONS(...)) = 0` would conclude that there is no solution. This
    departure is the maintainer's decision, made after reviewing Derive's answer; don't
    change it to follow Derive without asking.
    """
    if not isinstance(part, _Branch):
        row = _conditional_row(part, symbols)
        return [] if row is None else [row]
    condition = sp.And(*part.conditions)
    if part.found.everything:
        constants = part.found.arbitrary or tuple(arbitrary(context) for _ in symbols)
        return [tuple(sp.Piecewise((value, condition)) for value in constants)]
    rows = [
        tuple(sp.Piecewise((value, condition)) for value in row)
        for row in part.found.rows
    ]
    for inner in part.found.others:
        if isinstance(inner, _Branch):
            inner = _Branch((*inner.conditions, *part.conditions), inner.found)
        else:
            inner = _conjoined(inner, part.conditions)
        rows.extend(_conditional_rows(inner, symbols, context))
    return rows


def _conditional_row(
    part: sp.Basic, symbols: tuple[sp.Basic, ...]
) -> tuple[sp.Basic, ...] | None:
    """The values of a disjunct that solves every variable explicitly under conditions on
    the parameters, `x = 2 AND a = b`, as `(IF(a = b, 2),)`, or None for any other
    disjunct."""
    if not isinstance(part, sp.And):
        return None
    values: dict[sp.Basic, sp.Basic] = {}
    conditions = []
    for relation in part.args:
        if not relation.has(*symbols):
            conditions.append(relation)
        elif (
            isinstance(relation, sp.Equality)
            and relation.lhs in symbols
            and relation.lhs not in values
            and not relation.rhs.has(*symbols)
        ):
            values[relation.lhs] = relation.rhs
        else:
            return None
    if len(values) != len(symbols) or not conditions:
        return None
    condition = sp.And(*conditions)
    return tuple(sp.Piecewise((values[symbol], condition)) for symbol in symbols)


# -- NSOLVE and NSOLUTIONS ------------------------------------------------------


def nsolve_head(
    args: Sequence[sp.Basic], context: Context, listing: bool
) -> sp.Basic | None:
    """`NSOLVE(u, x)` (`listing` off) or `NSOLUTIONS(u, x)` (on), with an optional
    domain or bounds, or None if the call takes no numeric solving: a system, a vector
    of variables, an inequality, or an equation with a parameter in it. For `NSOLVE`
    None also if the search neither finds a root nor proves there is none; `NSOLUTIONS`
    lists the roots found.

    An equation already decided, as `1/(x - 1/3) = 0` is in the bounds 0 and 1, has no
    root if false. If true, or if the difference of its sides is zero exactly, every
    value solves it, and the answer is the one `SOLVE` or `SOLUTIONS` gives
    (`_identity`).
    """
    call = _read(args, one=False)
    if call is None or call.listed or len(call.names) != 1:
        return None
    target = call.target
    if isinstance(target, Relational) and not isinstance(target, sp.Equality):
        return None
    if isinstance(target, (Vector, Boolean)) and not isinstance(
        target, (sp.Equality, BooleanAtom)
    ):
        return None
    if target is sp.false:
        return Vector() if listing else sp.false
    if target is sp.true:
        residual = sp.S.Zero
    else:
        residual = target.lhs - target.rhs if isinstance(target, sp.Equality) else target
    if not isinstance(residual, sp.Expr):
        return None
    symbols = _symbols(residual, call.names)
    (symbol,) = symbols
    if residual.free_symbols - {symbol}:
        return None
    if call.bounds is not None:
        low, high = call.bounds
        if not (low is -sp.oo or high is sp.oo) and (high - low).is_positive is not True:
            return None
        if low is sp.oo or high is -sp.oo:
            return None
    if residual.is_zero or _cancels(residual, symbol):
        return _identity(symbol, call, context, listing)
    roots = numeric_roots(residual, symbol, context, call.real, call.bounds)
    if listing:
        return Vector(*(roots or ()))
    if roots is None:
        return None
    disjuncts = [sp.Eq(symbol, root, evaluate=False) for root in roots]
    if not disjuncts:
        return sp.false
    return InOrderOr(*disjuncts)


def _identity(
    symbol: sp.Symbol, call: _Call, context: Context, listing: bool
) -> sp.Basic | None:
    """`NSOLVE` or `NSOLUTIONS` of an equation every value solves, as `SOLVE` or
    `SOLUTIONS` gives it: `true` or the range of the bounds, `[@1]` or, with bounds,
    no vector of values (None)."""
    found = _Found(everything=True)
    if call.bounds is not None:
        found = _bounded(found, (symbol,), call.bounds, context, call.real)
    if listing:
        if found.intervals:
            return None
        if found.everything:
            return Vector(arbitrary(context))
        return Vector(*(row[0] for row in found.rows))
    disjuncts = _disjuncts(found, (symbol,), context, arranged=True)
    if disjuncts == [(sp.true, ())]:
        return sp.true
    return _either(disjuncts)
