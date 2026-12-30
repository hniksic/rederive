"""Substitution that respects the variables an expression binds.

The variable of a definite integral, a sum over a range, a limit or a transform is its
own: a value is not substituted for it, and a value that mentions a variable of the same
name mentions another one. So `a = t` in `INT(F(a*t), t, 0, 1)` is `INT(F(t*t_), t_, 0,
1)`, not `INT(F(t^2), t, 0, 1)`. The bound variable is renamed as the printer names a
sympy dummy, with as many `_` after its name as it takes to name nothing else there. Its
limits are outside its scope: `t = 5` in `INT(F(t), t, 1, t)` is `INT(F(t), t, 1, 5)`.

The variable of an indefinite integral, sum or product, a derivative or a Taylor
polynomial is free: the expression is a function `H(t)` of it, which is the function at
the point `t`, `SUBS(H(t_), [t_], [t])`. Written so, its variable is bound and a value
goes inside as it does in a definite integral. So `a = t` in `INT(F(a, t), t)` is
`SUBS(INT(F(t, t_), t_), [t_], [t])`, not an integral of `F(t, t)`, and `t = 2` is
`SUBS(INT(F(a, t), t), [t], [2])`.

This is about substituting into a computed value. Evaluation reads the name of an
assigned variable, a parameter or an iterate as what it stands for, in the scope it is
written in: `ITERATE(1 + INT(u, x, 0, x), u, 1, 3)` is a Picard iteration, whose `u` is an
expression in the `x` integrated over.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypeVar

import sympy as sp
from sympy.concrete.expr_with_limits import ExprWithLimits
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational

from rederive.engine.fresh import forgotten
from rederive.engine.vectors import Vector
from rederive.syntax.names import BINDING_FUNCTIONS, BINDING_THROUGHOUT

__all__ = [
    "SYMBOL_TYPES",
    "antiderives",
    "binding_parts",
    "binds_first",
    "binds_values",
    "dummy_binding",
    "function_of_second",
    "kept_apart",
    "performed",
    "renamed_apart",
    "replaceable",
    "replaced",
    "substituted_apart",
    "variable_places",
]

Values = Mapping[sp.Basic, sp.Basic]
Rebuild = Callable[[sp.Basic, Sequence[sp.Basic]], sp.Basic]

#: The types of the symbols a call can bind.
SYMBOL_TYPES = frozenset({sp.Symbol, sp.Dummy})


# -- the heads that bind -----------------------------------------------------------

#: The heads `H(u, x, ...)` whose variable `x` is bound in `u` alone.
_BINDING_FIRST: set[type] = {sp.Limit}

#: The heads `H(u, x, ...)` that are functions of their variable `x`.
_FUNCTIONS_OF_SECOND: set[type] = set()

Head = TypeVar("Head", bound=type)


def _subs_apart(head: Head) -> Head:
    """`head` with its `_eval_subs` made to keep its variable apart from one in the
    value."""
    sympy_subs = head._eval_subs
    if hasattr(sympy_subs, "__wrapped__"):
        return head

    @functools.wraps(sympy_subs)
    def _eval_subs(self: sp.Basic, old: sp.Basic, new: sp.Basic) -> sp.Basic | None:
        if isinstance(old, sp.Symbol) and isinstance(new, sp.Basic):
            made = substituted_apart(self, {old: new})
            if made is not None:
                return made
        return sympy_subs(self, old, new)

    head._eval_subs = _eval_subs
    return head


def binds_first(head: Head) -> Head:
    """Declare that `head(u, x, ...)` binds `x` in `u`, for sympy's `subs` too."""
    _BINDING_FIRST.add(head)
    return _subs_apart(head)


def function_of_second(head: Head) -> Head:
    """Declare that `head(u, x, ...)` is a function of `x`, as an antiderivative is, for
    sympy's `subs` too."""
    _FUNCTIONS_OF_SECOND.add(head)
    return _subs_apart(head)


def dummy_binding(name: str, rest: int) -> bool:
    """Whether a call of the binding function `name`, with `rest` arguments after its
    variable, ranges the variable over values, so that its name is immaterial to the
    value: a sum, a generated vector, a definite integral, a limit, an iteration. A
    derivative, an antiderivative and a Taylor polynomial are functions of their
    variable instead."""
    if name in ("DIF", "TAYLOR"):
        return False
    return name != "INT" or rest >= 2


def binding_parts(binder: sp.Basic) -> tuple[list[int], list[sp.Symbol]]:
    """The places of the arguments of the standing binding call `binder` in which its
    variables are bound, and its variables (see `binds_values`)."""
    name = str(binder.func)
    args = binder.args
    if name == "SORT":
        return [1], [args[2], args[3]]
    index = args[1]
    variables = list(index.args) if isinstance(index, Vector) else [index]
    if name in BINDING_THROUGHOUT:
        return [0, *range(2, len(args))], variables
    return [0], variables


def variable_places(binder: sp.Basic) -> list[int]:
    """The places of the variables among the arguments of the standing binding call
    `binder`."""
    return [2, 3] if str(binder.func) == "SORT" else [1]


def binds_values(part: sp.Basic) -> bool:
    """Whether `part` is a standing call of a binding function that ranges its
    variables over values (see `dummy_binding`), of `SORT` by a test, or of `SUBST(u, v,
    w)`: one whose variables are its own, whatever their names."""
    if not isinstance(part, AppliedUndef):
        return False
    name = str(part.func)
    args = part.args
    if name == "SORT":
        variables = list(args[2:])
        if len(args) != 4:
            return False
    else:
        if name not in BINDING_FUNCTIONS and not (name == "SUBST" and len(args) == 3):
            return False
        if len(args) < 2 or not dummy_binding(name, len(args) - 2):
            return False
        index = args[1]
        variables = list(index.args) if isinstance(index, Vector) else [index]
    return _symbols(variables)


def _symbols(variables: Sequence[sp.Basic]) -> bool:
    return bool(variables) and all(type(each) in SYMBOL_TYPES for each in variables)


def _variables_of_function(value: sp.Basic) -> list[sp.Basic] | None:
    """The variables `value` is a function of where its head differentiates,
    antidifferentiates or expands in them, or None."""
    if isinstance(value, sp.Derivative):
        # Not `variables`, which raises for a derivative of symbolic order.
        variables = [variable for variable, _ in value.variable_count]
    elif type(value) in _FUNCTIONS_OF_SECOND:
        variables = [value.args[1]]
    elif isinstance(value, AppliedUndef) and len(value.args) >= 2:
        name, rest = str(value.func), len(value.args) - 2
        if not (
            name in ("DIF", "TAYLOR")
            or (name in ("INT", "SUM", "PRODUCT") and rest == 0)
        ):
            return None
        variables = [value.args[1]]
    else:
        return None
    return list(dict.fromkeys(variables)) if _symbols(variables) else None


def antiderives(value: sp.Basic) -> bool:
    """Whether `value` is an indefinite integral, sum or product, or a Taylor polynomial:
    a function of its variable, other than a derivative, that nothing works out."""
    if isinstance(value, ExprWithLimits):
        return any(len(limit) == 1 for limit in value.limits)
    return not isinstance(value, sp.Derivative) and (
        _variables_of_function(value) is not None
    )


# -- names ---------------------------------------------------------------------------


def _parts(name: str) -> list[str]:
    """The names a subscripted variable's name is made of: `v SUB i` is of `v` and
    `i`."""
    return [part.strip("()") for part in name.split(" SUB ")]


#: What tells a variable from others: a name, or the symbol itself where it is a sympy
#: dummy, which is no other variable whatever its name.
Mark = str | sp.Dummy


def _mark(variable: sp.Symbol) -> Mark:
    return variable if isinstance(variable, sp.Dummy) else variable.name


def _mentioned(values: Iterable[sp.Basic]) -> set[Mark]:
    """The variables free in `values`, those within a subscripted one's name included."""
    marks: set[Mark] = set()
    for value in values:
        for symbol in value.free_symbols:
            if isinstance(symbol, sp.Dummy):
                marks.add(symbol)
            else:
                name = getattr(symbol, "name", "")
                marks.update((name, *_parts(name)))
    return marks


def _renamed(name: str, renaming: Mapping[str, str]) -> str:
    """`name` with each name of `renaming` in it replaced: `v SUB i` with `i` renamed
    `i_` is `v SUB i_`."""
    return "".join(
        renaming.get(part, part) for part in re.split(r"( SUB |\(|\))", name)
    )


def _fresh(name: str, taken: set[str]) -> str:
    """`name` with as many `_` as it takes to be none of `taken`, names in lower case;
    the name returned is added to them."""
    base, subscript, rest = name.partition(" SUB ")
    while True:
        base += "_"
        made = base + subscript + rest
        if made.lower() not in taken:
            taken.add(made.lower())
            return made


# -- substituting ----------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def replaceable(value: sp.Basic) -> bool:
    """Whether substituting a symbol into `value` by `subs` only replaces its
    occurrences and rebuilds the parts above them: no part binds a variable (an
    integral, a sum, a derivative, a lambda) or substitutes in its own way (a
    piecewise function skips its false branches, a deferred limit substitutes into its
    point only)."""
    return all(_replaces_plainly(type(part)) for part in sp.preorder_traversal(value))


forgotten(replaceable.cache_clear)


@functools.cache
def _replaces_plainly(kind: type) -> bool:
    """Whether `subs` substitutes a symbol into an object of class `kind` by
    substituting into its operands and building it again from them."""
    method = getattr(kind, "_eval_subs", None)
    return method in _PLAIN_SUBSTITUTION and not any(
        "bound_symbols" in vars(base) for base in kind.__mro__ if base is not sp.Basic
    )


#: The `_eval_subs` methods that, for a symbol, leave the substitution to the operands
#: (`Pow` and `exp` replace a base that is the symbol, which is the same).
_PLAIN_SUBSTITUTION = frozenset(
    {
        sp.Basic._eval_subs,
        sp.Symbol._eval_subs,
        sp.Number._eval_subs,
        sp.Add._eval_subs,
        sp.Mul._eval_subs,
        sp.Pow._eval_subs,
        sp.exp._eval_subs,
        sp.core.function.Application._eval_subs,
    }
)


def replaced(
    value: sp.Basic, mapping: Values, *, rebuild: Rebuild | None = None
) -> sp.Basic:
    """`value` with each subexpression that is a key of `mapping` replaced by its value,
    all at once, its bound variables left alone and renamed where a value mentions one
    of the same name.

    An indefinite integral or the like that can't take a value inside it is then a `Subs`
    (see the module docstring), as a derivative is.

    The caller may supply the constructors for changed operands. In
    particular SUBST must choose a root's branch before evaluating any
    function of that root.

    A relation is rebuilt unevaluated, as conversion builds one, so that simplifying
    the result decides it as it decides the relation written out (see
    `pipeline._relation`): sympy would decide `x = #i` false for a real `x`, where
    `[x = #i]` stands, and fail on `x < #i`, where `[x < #i]` stands."""
    return _Substituting(rebuild=rebuild).of(value, mapping, {})


def substituted_apart(value: sp.Basic, mapping: Values) -> sp.Basic | None:
    """`replaced` where sympy's `subs` would let a variable of `value` capture one in a
    value of `mapping`, whose keys are symbols, or where one is for the variable of an
    indefinite integral or the like; None elsewhere.

    Sympy writes `Integral(F(x), x)` at 3 as an integral with one end, `(x, 3)`, which the
    notation can't: `INT(u, x, 3)` is an antiderivative with the constant 3."""
    if not _may_capture(value, mapping):
        return None
    substituting = _Substituting()
    made = substituting.of(value, mapping, {})
    return made if substituting.captured else None


def performed(value: sp.Subs) -> sp.Basic:
    """`value` with its points put in one after another, as sympy reads a `Subs`."""
    made = value.expr
    for variable, point in zip(value.variables, value.point, strict=True):
        made = replaced(made, {variable: point})
    return made


def kept_apart(value: sp.Basic, mapping: Values) -> sp.Basic | None:
    """`value` with its bound variables renamed apart from those in the values of
    `mapping`, so that substituting them captures none; None where an indefinite integral
    or the like can't take them inside it. A derivative that can't is taken at a point."""
    if not _may_capture(value, mapping):
        return value
    renaming = _Substituting(substitutes=False)
    made = renaming.of(value, mapping, {})
    return None if renaming.blocked else made


def renamed_apart(binder: sp.Basic, mapping: Values) -> sp.Basic:
    """The standing binding call `binder` (see `binds_values`) with its own variables
    renamed apart from those in the values of `mapping`, and nothing within it changed."""
    scoped, variables = binding_parts(binder)
    inside = [binder.args[place] for place in scoped]
    (_, fresh), _ = _entered(inside, variables, mapping, {})
    if not fresh:
        return binder
    renamed = {*scoped, *variable_places(binder)}
    return binder.func(
        *(
            part.xreplace(fresh) if place in renamed else part
            for place, part in enumerate(binder.args)
        )
    )


def _may_capture(value: sp.Basic, mapping: Values) -> bool:
    """A quick test that is false only where no variable of `value` can capture one of
    the values of `mapping`, nor is an indefinite integral's given a value."""
    names = _mentioned(mapping.values())
    return any(
        _names_variable(part, names, mapping) for part in sp.preorder_traversal(value)
    )


def _names_variable(part: sp.Basic, names: set[Mark], mapping: Values) -> bool:
    """Whether `part` binds a variable named in `names`, or is a function of its variable,
    which a value may turn into another variable in it."""
    variables = _variables_of_function(part)
    if variables is not None:
        return bool(names) or any(each in mapping for each in variables)
    if isinstance(part, ExprWithLimits):
        if any(len(limit) == 1 and limit[0] in mapping for limit in part.limits):
            return True
        variables = [limit[0] for limit in part.limits]
    elif isinstance(part, (sp.Subs, sp.Lambda)):
        variables = list(part.variables)
    elif type(part) in _BINDING_FIRST:
        variables = [part.args[1]]
    elif binds_values(part):
        variables = binding_parts(part)[1]
    else:
        return False
    return any(_mark(each) in names for each in variables if each.is_Symbol)


class _Substituting:
    """One substitution into an expression.

    `of` takes the values asked for and, apart from them, the fresh names given to bound
    variables, which are substituted along with them. Without `substitutes`, the bound
    variables are renamed and nothing else is done.
    """

    def __init__(self, substitutes: bool = True, rebuild: Rebuild | None = None) -> None:
        self.rebuild = rebuild
        self.substitutes = substitutes
        #: Whether a variable was renamed, or is a function's own and was given a value.
        self.captured = False
        #: Whether that was an indefinite integral or the like, not a derivative.
        self.blocked = False

    def of(self, value: sp.Basic, mapping: Values, fresh: Values) -> sp.Basic:
        if self.substitutes and value in mapping:
            return mapping[value]
        if value in fresh:
            return fresh[value]
        if not value.args or isinstance(value, (sp.Symbol, sp.CRootOf)):
            return value
        if not mapping and not fresh:
            return value
        made = self._bound(value, mapping, fresh)
        if made is not None:
            return made
        return self._rebuilt(
            value, [self.of(part, mapping, fresh) for part in value.args]
        )

    def _rebuilt(self, value: sp.Basic, parts: Sequence[sp.Basic]) -> sp.Basic:
        if all(new is old for new, old in zip(parts, value.args, strict=True)):
            return value
        try:
            if isinstance(value, Relational):
                return value.func(*parts, evaluate=False)
            if self.rebuild is not None:
                return self.rebuild(value, parts)
            return value.func(*parts)
        except Exception:
            return value.xreplace(dict(zip(value.args, parts, strict=True)))

    def _bound(
        self, value: sp.Basic, mapping: Values, fresh: Values
    ) -> sp.Basic | None:
        """`of` a head that binds a variable or is a function of one; None for any
        other."""
        variables = _variables_of_function(value)
        if variables is not None:
            derivative = isinstance(value, sp.Derivative)
            if self._moved([value], variables, mapping, fresh, derivative) is not None:
                return None
            if self.blocked and not self.substitutes:
                return value
            forced = self._forced(variables, mapping, fresh)
            (inner, names), news = self._entered(
                list(value.args), variables, mapping, fresh, forced
            )
            made = self._rebuilt(
                value, [self.of(part, inner, names) for part in value.args]
            )
            return self._at_points(made, variables, news, mapping, fresh)
        if isinstance(value, sp.Derivative) and self.substitutes:
            # By a function, as sympy writes some: its own substitution knows how.
            if any(variable in mapping for variable, _ in value.variable_count):
                return value.subs(mapping)
            return None
        if isinstance(value, ExprWithLimits):
            return self._ranged(value, mapping, fresh)
        if isinstance(value, sp.RootSum) and len(value.args) == 3:
            # The polynomial's variable is the summand's, as `ROOT_SUM` writes them.
            polynomial, summand, variable = value.args
            body = summand(variable)
            (inner, names), (new,) = self._entered(
                [polynomial, body], [variable], mapping, fresh
            )
            parts = [self.of(polynomial, inner, names), self.of(body, inner, names)]
            if parts == [polynomial, body]:
                return value
            return sp.RootSum(parts[0], sp.Lambda(new, parts[1]), new)
        if isinstance(value, sp.Lambda):
            own = list(value.variables)
            (inner, names), news = self._entered([value.expr], own, mapping, fresh)
            return self._rebuilt(
                value,
                [
                    value.signature.xreplace(dict(zip(own, news, strict=True))),
                    self.of(value.expr, inner, names),
                ],
            )
        if isinstance(value, sp.Subs):
            scoped, places, own = [0], [1], list(value.variables)
        elif type(value) in _BINDING_FIRST and _symbols(value.args[1:2]):
            scoped, places, own = [0], [1], [value.args[1]]
        elif binds_values(value):
            (scoped, own), places = binding_parts(value), variable_places(value)
        else:
            return None
        outside = {
            place: self.of(part, mapping, fresh)
            for place, part in enumerate(value.args)
            if place not in scoped and place not in places
        }
        # Sympy's limit can't approach a point written with its own variable.
        forced = (
            [each for each in own if _mark(each) in _mentioned([outside[2]])]
            if isinstance(value, sp.Limit)
            else []
        )
        (inner, names), news = self._entered(
            [value.args[place] for place in scoped], own, mapping, fresh, forced
        )
        renaming = {
            old: new for old, new in zip(own, news, strict=True) if old != new
        }
        return self._rebuilt(
            value,
            [
                self.of(part, inner, names)
                if place in scoped
                else part.xreplace(renaming)
                if place in places and renaming
                else outside.get(place, part)
                for place, part in enumerate(value.args)
            ],
        )

    def _ranged(
        self, value: ExprWithLimits, mapping: Values, fresh: Values
    ) -> sp.Basic:
        """`of` an integral, sum or product: each variable, from the outermost, is bound
        in the function and in the limits of the variables inside it."""
        limits = [list(limit) for limit in value.limits]
        given, names = mapping, fresh
        function = value.function
        free = [limit[0] for limit in limits if len(limit) == 1]
        forced = self._forced(free, mapping, fresh)
        news = {}
        for place in reversed(range(len(limits))):
            variable, *ends = limits[place]
            inside = [function]
            for _, *inner_ends in limits[:place]:
                inside += inner_ends
            if ends:
                new_ends = [self.of(end, given, names) for end in ends]
                (given, names), (new,) = self._entered(
                    inside, [variable], given, names
                )
                limits[place] = [new, *new_ends]
                continue
            moved = self._moved([*inside, variable], [variable], given, names)
            if moved is None:
                if self.blocked and not self.substitutes:
                    return value
                (given, names), moved = self._entered(
                    inside, [variable], given, names, forced
                )
                news[variable] = moved[0]
            limits[place] = moved
        made = self.of(function, given, names)
        new_limits = [sp.Tuple(*limit) for limit in limits]
        rebuilt = self._rebuilt(
            value,
            [
                new if new != old else old
                for new, old in zip([made, *new_limits], value.args, strict=True)
            ],
        )
        return self._at_points(
            rebuilt, list(news), list(news.values()), mapping, fresh
        )

    def _image(self, variable: sp.Basic, mapping: Values, fresh: Values) -> sp.Basic:
        """What goes in place of `variable`."""
        if self.substitutes and variable in mapping:
            return mapping[variable]
        return fresh.get(variable, variable)

    def _forced(
        self, variables: list[sp.Basic], mapping: Values, fresh: Values
    ) -> list[sp.Basic]:
        """Those of `variables`, of one function, to rename since the value of another one
        mentions them: the points of a `Subs` are put in one after another."""
        points = {
            each: point
            for each in variables
            if (point := self._image(each, mapping, fresh)) != each
        }
        return [
            each
            for each in points
            if _mark(each)
            in _mentioned([point for other, point in points.items() if other != each])
        ]

    def _at_points(
        self,
        value: sp.Basic,
        variables: list[sp.Basic],
        news: list[sp.Basic],
        mapping: Values,
        fresh: Values,
    ) -> sp.Basic:
        """`value`, a function of `news`, at what is asked for in place of the
        `variables` they stand for."""
        points = [
            (new, point)
            for variable, new in zip(variables, news, strict=True)
            if (point := self._image(variable, mapping, fresh)) != new
        ]
        return sp.Subs(value, *zip(*points, strict=True)) if points else value

    def _entered(
        self,
        inside: list[sp.Basic],
        variables: list[sp.Basic],
        mapping: Values,
        fresh: Values,
        forced: Sequence[sp.Basic] = (),
    ) -> tuple[tuple[Values, Values], list[sp.Basic]]:
        """`_entered`, noting whether a variable had to be renamed."""
        entered, news = _entered(inside, variables, mapping, fresh, forced)
        if news != variables:
            self.captured = True
        return entered, news

    def _moved(
        self,
        parts: list[sp.Basic],
        variables: list[sp.Basic],
        mapping: Values,
        fresh: Values,
        derivative: bool = False,
    ) -> list[sp.Basic] | None:
        """What `variables` become in a function of them made of `parts`, or None where
        the values can't go inside it: one mentions a variable of the function, or is
        itself no variable, or one the function mentions already. Where nothing is
        substituted yet, a `derivative` can still be taken at any value of its own
        variables, so only the other values count."""
        if derivative and not self.substitutes:
            news = [fresh.get(each, each) for each in variables]
        else:
            news = [mapping.get(each, fresh.get(each, each)) for each in variables]
        own = _mentioned(variables)
        changed = news != variables
        free = set().union(*(part.free_symbols for part in parts))
        marks = _mentioned(news) if _symbols(news) else own
        brought = [
            new
            for key, new in mapping.items()
            if key not in variables
            and _occurs(key, parts, free)
            and (changed or not own & _mentioned([key]))
        ]
        if changed:
            brought += free.difference(mapping, fresh, variables)
        if (
            _symbols(news)
            and len(set(news)) == len(news)
            and marks.isdisjoint(_mentioned(brought))
        ):
            self.captured |= changed
            return [self._image(each, mapping, fresh) for each in variables]
        self.captured = True
        self.blocked |= not derivative
        return None


def _entered(
    inside: list[sp.Basic],
    variables: list[sp.Basic],
    mapping: Values,
    fresh: Values,
    forced: Sequence[sp.Basic] = (),
) -> tuple[tuple[Values, Values], list[sp.Basic]]:
    """The values and the fresh names that apply in `inside`, where `variables` are bound,
    and the variables, renamed where a value that goes in mentions one, or where `forced`.

    A key that itself mentions a bound variable, as `F(t)` for `INT(F(t), t, 0, 1)`, is
    written in the scope of it, and so is its value.
    """
    values = {key: new for key, new in mapping.items() if key not in variables}
    fresh = {key: new for key, new in fresh.items() if key not in variables}
    own = {_mark(variable) for variable in variables}
    written_inside = {key for key in values if own & _mentioned([key])}
    free = set().union(*(part.free_symbols for part in inside))
    brought = _mentioned(
        new
        for key, new in values.items()
        if key not in written_inside and _occurs(key, inside, free)
    )
    clashing = [each for each in variables if _mark(each) in brought or each in forced]
    if not clashing:
        return (values, fresh), variables
    taken = {
        name.lower()
        for parts in (inside, variables, mapping, mapping.values(), fresh.values())
        for part in parts
        for symbol in part.atoms(sp.Symbol)
        for name in (symbol.name, *_parts(symbol.name))
    }
    moved = {
        each: sp.Symbol(_fresh(each.name, taken), **each.assumptions0)
        for each in clashing
    }
    # A subscripted variable is renamed with the variables its name is made of.
    renaming = {
        each.name: new.name for each, new in moved.items() if type(each) is sp.Symbol
    }
    for symbol in free:
        if type(symbol) is sp.Symbol and symbol not in moved:
            name = _renamed(symbol.name, renaming)
            if name != symbol.name:
                moved[symbol] = sp.Symbol(name, **symbol.assumptions0)
    values = {
        key: new.xreplace(moved) if key in written_inside else new
        for key, new in values.items()
    }
    return (values, {**fresh, **moved}), [moved.get(each, each) for each in variables]


def _occurs(key: sp.Basic, parts: list[sp.Basic], free: set[sp.Basic]) -> bool:
    """Whether `key` is in `parts`, whose free symbols are `free`."""
    if isinstance(key, sp.Symbol):
        return key in free
    return any(part.has(key) for part in parts)


# -- sympy's own substitution -----------------------------------------------------------


def _limit_subs(self: sp.Limit, old: sp.Basic, new: sp.Basic) -> sp.Basic | None:
    """A value for a limit's variable goes into its point only."""
    expression, variable, point, direction = self.args
    if old == variable:
        return self.func(expression, variable, point._subs(old, new), direction)
    return None


# SymPy issue, still in 1.15.0rc3: subs into an integral, sum or product captures its
# variable: `Integral(F(a*t), (t, 0, 1)).subs(a, t)` is `Integral(F(t**2), (t, 0, 1))`.
# It is item I6 of https://github.com/sympy/sympy/issues/31287. `Limit` has no
# substitution of its own, so a value also replaces its variable: `Limit(F(x), x,
# 0).subs(x, 3)` is `Limit(F(3), 3, 0)`. This doesn't reach `subs` with
# `simultaneous=True`, which puts the values in by `xreplace`: use `substituted_apart`.
sp.Limit._eval_subs = _limit_subs
_subs_apart(ExprWithLimits)
_subs_apart(sp.Limit)


# SymPy issue, still in 1.15.0rc3: the numeric value of a `Subs` is that of its `doit`,
# without end where that is the `Subs` itself: `Subs(Derivative(F(x), x), x, 2).evalf()`
# raises RecursionError. The printer asks for it to order the terms of a sum.
def _subs_evalf(self: sp.Subs, *args, **options) -> sp.Basic:
    """The numeric value of a `Subs`, or the `Subs` where it can't be performed."""
    made = self.doit()
    return made if isinstance(made, sp.Subs) else made.evalf(*args, **options)


sp.Subs.evalf = sp.Subs.n = _subs_evalf
