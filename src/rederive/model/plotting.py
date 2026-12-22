"""Classification of an expression into a plot kind.

The app classifies an expression to build the request for its plot, and the plot session
reads it again for the window it lands in. The tree shape and free variables suffice for
both, so neither needs the engine.

The variables come from `session.variables`, which resolves labels, assigned
variables and defined functions, so `#3` classifies by what it refers to. The rest
is read from the pure-Python `Node`, so this module is testable without an engine.

An expression has a reading in a 2D window and one in a 3D window, either possibly
none: `SIN(x)` is a curve in the plane and the surface `z = SIN(x)` in space, and
`x^2 + y^2 = 4` is a circle in the plane and a cylinder in space. The window the plot
goes to decides which is drawn. Where no window is open, the expression chooses (see
`Readings.chosen`). The reading in the plane is in Cartesian coordinates; a polar window
reads it in its own (see `Plot.reread`).

In a window, each name is a variable or a number for every plot there, and the window
knows which (see `plot.sliders.Roles`). Reading an expression decides it for the names
the window doesn't know yet: the variables on the order list, the letter an equation is
solved for, and where that leaves nothing to draw over, the other names, from the end of
the alphabet backward, are variables. All others are numbers, set by sliders, and the
expression is read as if it held numbers in their place (see `Readings.reading`).

Some precedence choices stand out: `[SIN(t), COS(t)]` is a parametric pair rather
than a two-curve family (two curves are just two Plot commands into the same window),
and `[x+y, x-y]` is a pair of surfaces, since parametric needs exactly one variable. A
vector of three expressions in one or two variables is one space curve or one
parametric surface in space, as Derive reads it, rather than three curves or three
surfaces; written as equations (`[y = x, y = x^2, y = x^3]`, `[z = x*y, z = x + y, z =
x - y]`), its members are plotted one by one again. Three numbers are a point in a 3D
window, but still three curves in a 2D one, and where no window is open.

An expression with no reading in either kind of window is refused with a message
explaining why, never just a beep.

`preferences` and `learned` translate the sticky plot preferences between the
settings store (words and integers) and the plot host (booleans and a pixel
size), one per direction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain, count

from rederive.model.expr import Kind, Node
from rederive.model.settings import Settings
from rederive.plot.model import ANGLE, AXES, RADIUS, names_in, solutions
from rederive.plot.protocol import (
    Add,
    Member,
    Options,
    PlotKind,
    Prefer,
    WindowKind,
    dimension,
)
from rederive.plot.sliders import Roles
from rederive.syntax import write_expression
from rederive.syntax.names import GREEK_NAMES

__all__ = [
    "Plotted",
    "Readings",
    "Unplottable",
    "classify",
    "drawn",
    "learned",
    "preferences",
    "readings",
]

#: Refusal for an expression whose shape can't be plotted, such as a four-column
#: matrix, a string or an assignment.
NOT_A_PLOT = "{text} is not an expression this can plot"

#: Relations that plot as a region rather than a curve. Only `=` is an implicit
#: curve; even `/=` is a region (the complement of a curve).
INEQUALITIES = frozenset({"<", "<=", ">", ">=", "/=", "≤", "≥", "≠"})

#: Node kinds that combine relations into a region, as in `x > 0 AND y > 0`.
COMBINATIONS = frozenset({Kind.NOT, Kind.AND, Kind.OR, Kind.XOR, Kind.IMP, Kind.IFF})

#: The kinds a member of a vector can have in a 2D window.
FLAT = frozenset({PlotKind.CURVE, PlotKind.IMPLICIT, PlotKind.REGION})


class Unplottable(Exception):
    """The expression can't be plotted; the message says why."""


@dataclass(frozen=True)
class Plotted:
    """What to send: the plot kind and its options.

    `variables` is in axis order: the abscissa or parameter first, and for a
    surface the two horizontal axes in the engine's canonical (arrival) order, as are
    the two parameters of a parametric surface and the three axes of an implicit
    surface.

    `node` is what to evaluate when it isn't the tree classified: the right side of
    `y = u(x)` or `z = f(x, y)`, or a vector with such members replaced by their right
    sides. `members` classifies each member of a family or a vector of surfaces, or
    each shape of a vector of them. Where those are not the members of the tree
    classified, since a nested vector was taken apart, `written` is the vector of them
    as they are written.

    `sliders` are the variables it isn't drawn over, each set by a slider.

    `axes` are the names along the two axes of a curve or a region that holds only one
    variable or none, the other name one that it doesn't hold.

    `turned` are the variables the user put on the angle and the distance of polar
    coordinates, "" for either that is left to the usual reading (see `Plot.curve`).

    `places` says on which axis, counted from 0, each variable stands whose axis later
    plots of the window follow. A plain expression in x stands over whatever axis is
    horizontal, which says nothing about where an equation has its x.
    """

    kind: PlotKind
    variables: tuple[str, ...] = ()
    vertical: str = ""
    node: Node | None = None
    members: tuple[Plotted, ...] = ()
    written: Node | None = None
    sliders: tuple[str, ...] = ()
    axes: tuple[str, ...] = ()
    turned: tuple[str, str] = ("", "")
    places: Mapping[str, int] = field(default_factory=dict, compare=False)

    @property
    def options(self) -> Options:
        """The classification as protocol options."""
        return Options(
            variables=self.variables,
            vertical=self.vertical,
            members=tuple(
                Member(
                    member.kind,
                    member.variables,
                    member.vertical,
                    member.sliders,
                    member.axes,
                )
                for member in self.members
            ),
            sliders=self.sliders,
            axes=self.axes,
            turned=self.turned,
        )


@dataclass(frozen=True)
class _Scope:
    """What a reading is made for: the kind of window, and what is known of its axes.

    `places` are the axes the window has its variables on, `lifted` the letters that
    equations have alone on the left, `order` the order list, and `taken` the names that
    an axis along which nothing varies can't go by, since they stand for something.
    """

    kind: WindowKind
    places: Mapping[str, int]
    lifted: frozenset[str]
    order: tuple[str, ...]
    taken: Callable[[str], bool]

    @property
    def flat(self) -> bool:
        return self.kind is WindowKind.TWO_D

    @property
    def size(self) -> int:
        """How many axes the window has."""
        return 2 if self.flat else 3

    def allows(self, plotted: Plotted | None) -> bool:
        """Whether `plotted` is a reading of this scope."""
        return plotted is not None and dimension(plotted.kind) is self.kind

    def holding(self, places: Mapping[str, int]) -> _Scope:
        """This scope with the axes of some more variables, for what is read next."""
        return replace(self, places={**places, **self.places})

    def arranged(self, names: Sequence[str]) -> list[str]:
        """The variables `names` of an equation or an inequality on the window's axes,
        horizontal first and the vertical one last, "" for an axis that none is on.

        One the window has an axis for goes there. Then come the letter an equation has
        alone on the left, which is the height (see `_rises`), and x, y and z on the
        axes of their names, and the rest take the free axes in the engine's order.
        """
        slots = [""] * self.size
        waiting = sorted(names, key=lambda name: name not in self.lifted)

        def put(name: str, at: int | None) -> None:
            if at is not None and at < len(slots) and not slots[at]:
                slots[at] = name
                waiting.remove(name)

        for name in list(waiting):
            put(name, self.places.get(name))
        for name in list(waiting):
            if name in self.lifted and self._rises(name, names):
                put(name, len(slots) - 1)
        for name in list(waiting):
            put(name, self._natural(name))
        for name in [name for name in names if name in waiting]:
            put(name, slots.index("") if "" in slots else None)
        return slots

    def floor(self, names: Sequence[str]) -> list[str]:
        """The variables of an expression in space on the two horizontal axes, "" for an
        axis that none is on."""
        slots = ["", ""]
        rest = []
        for name in names:
            at = self.places.get(name, self._natural(name))
            if at in (0, 1) and not slots[at]:
                slots[at] = name
            else:
                rest.append(name)
        for name in rest:
            slots[slots.index("")] = name
        return slots

    def filled(self, slots: Sequence[str]) -> tuple[str, ...]:
        """`slots` with a name for each axis that none is on, along which nothing
        varies: that of the axis, or another letter where that one stands for
        something."""
        found = list(slots)
        for at, name in enumerate(found):
            if not name:
                letters = chain(
                    (_named(self.order)[at],),
                    "wvutsrqponmlkjihgfedcbaxyz",
                    (f"x{number}" for number in count(1)),
                )
                found[at] = next(
                    one
                    for one in letters
                    if one not in found
                    and not self.taken(one)
                    and self.places.get(one, at) == at
                )
        return tuple(found)

    def _natural(self, name: str) -> int | None:
        """The axis of x, y or z. In the plane, z shares the vertical one with y."""
        if name not in AXES:
            return None
        return min(_named(self.order).index(name), self.size - 1)

    def _rises(self, name: str, names: Sequence[str]) -> bool:
        """Whether `name`, alone on the left of an equation in `names`, is its height.

        It is, but for a name that has a horizontal axis of its own and stands beside
        others that have one: `x = SIN(y)` is a curve along the y axis, and `y = x` in
        space the plane over that line. An equation in all three axes is a surface over
        the other two.
        """
        if self._natural(name) == self.size - 1:
            return True
        if name not in AXES and name not in self.order:
            return True
        others = [other for other in names if other != name]
        if self.size == 3 and len(others) == 2:
            return True
        return bool(others) and not any(
            other in AXES or other in self.order for other in others
        )


def _named(order: Sequence[str]) -> tuple[str, str, str]:
    """The names of the axes x, y and z, y first where the order list has it so."""
    x, y, z = AXES
    if x in order and y in order and order.index(y) < order.index(x):
        return y, x, z
    return x, y, z


@dataclass(frozen=True)
class Readings:
    """What an expression is in each kind of window, and where none is open.

    `node` is its tree, `names` its variables, most main first, and `order` the order
    list, whose variables are the likeliest axes. `assigned` tells whether the session
    gives a name a value.
    """

    node: Node
    names: tuple[str, ...]
    order: tuple[str, ...]
    assigned: Callable[[str], bool]

    def reading(
        self,
        kind: WindowKind,
        roles: Roles | None = None,
        polar: bool = False,
        first: str = "",
    ) -> Plotted | None:
        """The reading in a window of `kind`, if there is one, the coordinates of a 2D
        window being `polar` or not.

        `roles` says which names are variables and which numbers there; the expression
        is drawn over the variables it holds. It holds more than its shape takes where
        names meet that never did, such as t and x in `SIN(x - t)`. Then the likelier
        ones are drawn over, `first` before all, and the others get sliders. Names the
        window doesn't know become one or the other (see `_wanted`).
        """
        roles = roles or Roles()
        scope = _Scope(
            kind,
            roles.axes,
            frozenset(_lifted(self.node)),
            self.order,
            self.assigned,
        )
        wanted = self._wanted(kind, roles, polar, first)
        for many in range(len(wanted), -1, -1):
            found = self._over(wanted[:many], scope)
            if found is not None:
                return replace(found, turned=roles.turned_in(wanted[:many]))
        return None

    @cached_property
    def flat(self) -> Plotted | None:
        """The reading in a new 2D window."""
        return self.reading(WindowKind.TWO_D)

    @cached_property
    def solid(self) -> Plotted | None:
        """The reading in a new 3D window."""
        return self.reading(WindowKind.THREE_D)

    @cached_property
    def chosen(self) -> Plotted | None:
        """The reading drawn where no window is open, which opens one of its kind.

        That is a 3D window for a shape in space, such as three expressions, for an
        equation solved for z, and for what is drawn there over more of its axes than in
        the plane: `x*y`, `v = x*y` and `x^2 + y^2 + z^2 = 25`. Variables that are drawn
        over only since there are no others don't count, so `s = v*t` is a curve.
        """
        flat, solid = self.flat, self.solid
        if flat is None or solid is None or not self.names:
            return flat or solid
        if _triple(self.node) or _nested(self.node) or self._raised():
            return solid
        certain = set(self._certain(WindowKind.THREE_D, Roles(), False))
        spread = [len(certain - set(plotted.sliders)) for plotted in (flat, solid)]
        return solid if spread[1] > spread[0] else flat

    def _raised(self) -> bool:
        """Whether this is an equation solved for z, or a vector of them, and so a
        surface; but a function of one variable that is no axis, such as `z = t^2`, is a
        curve."""
        z = AXES[2]
        others: set[str] = set()
        alone = True
        for equation in _parts(self.node):
            found = dict(solutions(equation, self.names))
            if z not in found:
                return False
            others |= names_in(found[z]) & set(self.names)
            alone = alone and found[z].kind is Kind.NAME
        return alone or len(others) != 1 or bool(others & {*AXES, *self.order})

    def _wanted(
        self, kind: WindowKind, roles: Roles, polar: bool, first: str
    ) -> list[str]:
        """The names to draw the expression over, the likeliest first.

        They are the `_certain` ones, and where those leave nothing to draw over, all
        others that are no numbers. That is so for the height alone, as in `s = v*t`,
        but not for `y = a`: a name alone says what y is and not how it varies, so that
        is a level line.

        Three expressions have parameters, which are no axes, whatever they are called,
        so there all names count alike.
        """
        free = [name for name in self.names if name not in roles.numbers]
        ranked = _ranked(free, self.order, polar)
        spatial = kind is WindowKind.THREE_D
        lifted = _lifted(self.node)
        if spatial and (_triple(self.node) or _nested(self.node)):
            wanted = ranked
        else:
            certain = self._certain(kind, roles, polar)
            if not self._spanned(certain) and not self._level(certain):
                certain = certain | set(free)
            wanted = [name for name in ranked if name in certain]
            wanted.sort(key=lambda name: name not in lifted)
        return sorted(wanted, key=lambda name: name != first)

    def _certain(self, kind: WindowKind, roles: Roles, polar: bool) -> set[str]:
        """The names that are variables whatever else the expression holds: those that
        are variables in the window, and of the ones it doesn't know, those on the order
        list, in the plane only the first two of them the expression has, and a letter
        that is alone on the left of an equation. In polar coordinates r and a Greek
        letter come before the order list."""
        listed = [
            name
            for name in _ranked(self.names, self.order, polar)
            if name in self.order or (polar and (name == RADIUS or _greek(name)))
        ]
        if kind is WindowKind.TWO_D:
            left_out = set(listed[2:])
            listed = listed[:2]
        else:
            left_out = set()
        fresh = set(listed) | (_lifted(self.node) - left_out)
        return {
            name
            for name in self.names
            if name in roles.variables or (name in fresh and name not in roles.numbers)
        }

    def _spanned(self, names: set[str]) -> bool:
        """Whether `names` hold anything for the expression, or a member of a vector, to
        be drawn over, rather than just what its equation is solved for."""
        return bool(names - names_in(self.node)) or any(
            names & (names_in(part) - _lifted(part)) for part in _parts(self.node)
        )

    def _level(self, names: set[str]) -> bool:
        """Whether every equation says that an axis, one of `names`, is a name alone."""
        return all(
            any(
                name in names and name in self.order and other.kind is Kind.NAME
                for name, other in solutions(part, self.names)[:1]
            )
            for part in _parts(self.node)
        )

    def _over(self, over: Sequence[str], scope: _Scope) -> Plotted | None:
        """The reading over the variables `over`, the others being sliders."""
        names = tuple(name for name in self.names if name in over)
        sliders = tuple(name for name in self.names if name not in over)
        numbers = (names_in(self.node) | {*sliders}) - {*names}
        scope = replace(
            scope, taken=lambda name: name in numbers or self.assigned(name)
        )
        plotted = _read(self.node, names, scope)
        return None if plotted is None else _slid(plotted, self.node, sliders)


def _parts(node: Node) -> tuple[Node, ...]:
    """The members of a vector, or else the expression itself."""
    return node.children if node.kind is Kind.VECTOR else (node,)


def _lifted(node: Node) -> set[str]:
    """The letters that stand alone on the left of an equation and not on its right: v
    in `v = a*x`. Those of a vector's members are the vector's, but for one that others
    are given in, as y is in `[z = y + 1, y = 2]`."""
    if node.kind is Kind.VECTOR:
        found = [(_lifted(child), names_in(child)) for child in node.children]
        given = set().union(*(held - lifted for lifted, held in found))
        return set().union(*(lifted for lifted, _ in found)) - given
    if node.kind is not Kind.REL or node.value != "=" or len(node.children) != 2:
        return set()
    left, right = node.children
    alone = left.kind is Kind.NAME and str(left.value) not in names_in(right)
    return {str(left.value)} if alone else set()


def _slid(plotted: Plotted, node: Node, sliders: tuple[str, ...]) -> Plotted:
    """`plotted`, a reading of `node`, with `sliders`, each member with its own."""
    if not sliders:
        return plotted
    shapes = (plotted.node or node).children if plotted.members else ()
    held = [names_in(shape) for shape in shapes]
    return replace(
        plotted,
        sliders=sliders,
        members=tuple(
            replace(member, sliders=tuple(name for name in sliders if name in inside))
            for member, inside in zip(plotted.members, held, strict=True)
        ),
    )


def _ranked(names: Sequence[str], order: Sequence[str], polar: bool) -> list[str]:
    """`names`, those first that are the likelier plot variables.

    In polar coordinates those are r and a Greek letter, θ above the others, which are
    the distance and the angle there. Then come the variables on the order list, in its
    order, and then the others from the end of the alphabet backward, Latin letters
    before Greek ones: letters late in the alphabet usually vary and early ones are
    usually coefficients.
    """

    listed = [name for name in order if name in names]
    rest = sorted(set(names) - set(listed), reverse=True)
    rest.sort(key=lambda name: 2 if not name[:1].isalpha() else _greek(name))
    ranked = listed + rest
    if polar:
        angles = [name for name in (ANGLE, *rest) if name in names and _greek(name)]
        first = [name for name in (RADIUS, *angles[:1]) if name in names]
        ranked = first + [name for name in ranked if name not in first]
    return ranked


def _greek(name: str) -> bool:
    return name[:1] in GREEK_NAMES


def _triple(node: Node) -> bool:
    """Whether `node` is three plain expressions, a shape in space (see `_spatial`)."""
    children = node.children
    return (
        node.kind is Kind.VECTOR
        and len(children) == 3
        and all(_component(child) for child in children)
    )


def _nested(node: Node) -> bool:
    """Whether `node` is a vector holding three expressions, at any depth."""
    return node.kind is Kind.VECTOR and any(
        _triple(child) or _nested(child) for child in node.children
    )


def classify(
    node: Node,
    variables: Sequence[str],
    text: str = "",
    relation: str | None = None,
    assigned: Callable[[str], bool] | None = None,
    order: Sequence[str] = AXES,
) -> Readings:
    """Classify `node` as a plot in each kind of window, given the variables the engine
    found in it, most main first.

    `relation`, from `session.relation`, is the relational operator a non-relation
    tree evaluates to: `IM(u = v)` is a call but plots as the equation. A tree
    written as a relation is classified as written, regardless of evaluation.

    `assigned` tells whether the session gives a name a value. Such a name is no
    variable, so an axis along which nothing varies doesn't go by it.

    `order` is the order list, which `Manage Ordering` changes.

    Raises `Unplottable` if nothing fits in either kind of window, with the message for
    the message line.
    """
    found = _classified(node, variables, relation, assigned, order)
    if found.chosen is None:
        raise Unplottable(NOT_A_PLOT.format(text=text))
    return found


def readings(request: Add) -> Readings:
    """What the subject of `request` is in each kind of window."""
    subject = request.subject
    assert subject is not None
    context = request.context
    return _classified(
        subject.node,
        subject.variables,
        subject.relation,
        lambda name: context.assigned(name) is not None,
        context.order,
    )


def drawn(request: Add, plotted: Plotted) -> Add:
    """`request` drawn as `plotted`, a reading of its subject."""
    assert request.subject is not None
    node, options = request.subject.node, plotted.options
    if plotted.kind in (PlotKind.FAMILY, PlotKind.SURFACES):
        # A vector is one expression but several plots, so each element carries its
        # own text.
        written = plotted.written or node
        texts = tuple(write_expression(each) for each in written.children)
        options = replace(options, texts=texts)
    if request.pointwise:
        # What the expression calls may hold sliders that it isn't written in.
        members = tuple(
            replace(member, sliders=options.sliders) for member in options.members
        )
        options = replace(options, members=members)
    # The side of `y = u(x)` that is drawn, if that is not the whole tree.
    side = node if plotted.node is None else plotted.node
    return replace(request, kind=plotted.kind, node=side, options=options)


def _classified(
    node: Node,
    variables: Sequence[str],
    relation: str | None,
    assigned: Callable[[str], bool] | None,
    order: Sequence[str],
) -> Readings:
    """The readings of `node`, whether or not there are any (see `classify`)."""
    if node.kind is not Kind.REL and relation is not None:
        node = _as_relation(node, relation)
    known = assigned or (lambda _name: False)
    return Readings(node, tuple(variables), tuple(order), known)


def _read(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The first reading of `node` that `scope` allows, or None."""
    for reading in (_solved, _equation, _region, _vector, _scalar):
        plotted = reading(node, names, scope)
        if scope.allows(plotted):
            return plotted
    return None


def _as_relation(node: Node, relation: str) -> Node:
    """A placeholder relation with operator `relation` standing in for `node`.

    The sides are just `node`; only `_solved` inspects sides, and it needs a bare
    name on one side, which a wrapped call never is.
    """
    return Node(Kind.REL, node.start, node.end, (node, node), relation)


def _solved(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """`z = f(x, y)` or `y = u(x)`: an equation solved for the vertical axis.

    The lone variable is on the vertical axis (see `_Scope.arranged`), and what is drawn
    is the other side, so `y = 1/x` is the curve `1/x`, broken at its pole, rather than
    the zero contour of `y - 1/x`, which crosses zero there too. `x = 1/y` gives x as a
    function of y, which is drawn as an implicit curve.

    In space, a surface with fewer variables on the other side is constant along the
    axes that have none, as `z = y + 1`, `z = x^2` and `z = 5` are.
    """
    if len(names) > scope.size:
        return None
    slots = scope.arranged(names)
    for name, other in solutions(node, names):
        if name != slots[-1]:
            continue
        places = _placed(slots)
        if not scope.flat:
            floor = scope.filled(slots)[:2]
            return Plotted(PlotKind.SURFACE, floor, name, other, places=places)
        if slots[0]:
            return Plotted(PlotKind.CURVE, (slots[0],), name, other, places=places)
    return None


def _placed(slots: Sequence[str]) -> dict[str, int]:
    """The axis of each variable that stands in `slots`."""
    return {name: at for at, name in enumerate(slots) if name}


def _field(kind: PlotKind, names: tuple[str, ...], scope: _Scope) -> Plotted:
    """A plot of an equation or an inequality over the plane, in at most two names."""
    slots = scope.arranged(names)
    held = tuple(name for name in slots if name)
    axes = scope.filled(slots) if len(held) < 2 else ()
    return Plotted(kind, held, axes=axes, places=_placed(slots))


def _equation(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """`u = v`: in the plane, in at most two variables, the zero contour of `u - v`, and
    in space, in at most three, the surface where that is zero.

    The surface is free along the axes the equation doesn't hold, so `y = x` is a plane
    and `x^2 + y^2 = 4` a cylinder.
    """
    if node.kind is not Kind.REL or node.value != "=" or len(names) > scope.size:
        return None
    if scope.flat:
        return _field(PlotKind.IMPLICIT, names, scope)
    slots = scope.arranged(names)
    return Plotted(
        PlotKind.IMPLICIT_SURFACE, scope.filled(slots), places=_placed(slots)
    )


def _region(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """An inequality, or a boolean combination of relations: a region of the plane. In
    space it would be a solid, which isn't drawn."""
    if len(names) > 2 or not scope.flat:
        return None
    if node.kind in COMBINATIONS or (
        node.kind is Kind.REL and str(node.value) in INEQUALITIES
    ):
        return _field(PlotKind.REGION, names, scope)
    return None


def _vector(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The interpretations of a vector, in the order they are tried.

    A pair of plain expressions is a point or a parametric curve, and in space three
    are a space curve or a parametric surface (see `_spatial`). Constant points, alone
    or in vectors nested to any depth, are a data plot: pairs in the plane, triples in
    space. A vector that holds vectors is in space all the shapes it holds (see
    `_pieces`). Otherwise each member is plotted as what it is (see `_family_of`,
    `_floored` and `_pieces`).
    """
    if node.kind is not Kind.VECTOR or not node.children:
        return None
    children = node.children
    if scope.flat:
        if len(children) == 2 and all(_plain(child) for child in children):
            if not names:
                return Plotted(PlotKind.DATA, names)
            if len(names) == 1:
                return Plotted(PlotKind.PARAMETRIC, names)
        if not names and _points(node, 2):
            return Plotted(PlotKind.DATA, names)
    else:
        spatial = _spatial(node, names)
        if spatial is not None:
            return spatial
        if not names and _points(node, 3):
            return Plotted(PlotKind.POINTS, names)
    if any(child.kind is Kind.VECTOR for child in children):
        return None if scope.flat else _pieces(node, names, scope)
    if len(children) < 2:
        return None
    if scope.flat:
        return _family_of(node, names, scope)
    if _triple(node) and len(names) > 2:
        # One shape in more variables than it takes, not three surfaces.
        return None
    return _floored(node, names, scope) or _pieces(node, names, scope)


def _spatial(node: Node, names: tuple[str, ...]) -> Plotted | None:
    """`[x, y, z]`: three plain expressions that together hold one or two variables.

    In one variable it is a space curve, and in two a parametric surface, as in Derive,
    whose help says that "a three element vector will be plotted as a single parametric
    expression, rather than three separate expressions". Together is what counts: in
    `[2, s, t]` or `[s, t, s^2 - t^2]` some components hold fewer variables or none.
    A constant triple is left to the readings of constants.
    """
    if not _triple(node):
        return None
    if len(names) == 1:
        return Plotted(PlotKind.SPACE_CURVE, names)
    if len(names) == 2:
        return Plotted(PlotKind.PARAMETRIC_SURFACE, names)
    return None


def _family_of(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The members of a vector in one 2D window, each classified as it would be alone.

    So `[x = 4, x - 6, x^2]` is a vertical line and two curves. The members are curves,
    implicit curves and regions, and the curves share one abscissa.
    """
    members = [_member(child, names, scope) for child in node.children]
    found = [member for member in members if member is not None]
    if len(found) < len(members):
        return None
    abscissas = {
        member.variables[0]
        for member in found
        if member.kind is PlotKind.CURVE and member.variables
    }
    if len(abscissas) > 1:
        return None
    found = [
        replace(member, variables=tuple(abscissas))
        if member.kind is PlotKind.CURVE
        else member
        for member in found
    ]
    return _family(node, PlotKind.FAMILY, tuple(abscissas) or names, "", found)


def _floored(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The members of a vector as surfaces over one floor: expressions, and equations
    solved for one vertical axis. One in fewer variables is constant along the others,
    as `x` is in `[x + y, x]`."""
    slots = scope.arranged(names) if len(names) <= 3 else []
    vertical = ""
    sides = []
    for child in node.children:
        solved = dict(solutions(child, names))
        if slots and slots[2] in solved:
            vertical = slots[2]
            sides.append(solved[vertical])
        elif _component(child):
            sides.append(child)
        else:
            return None
    over = tuple(name for name in names if name != vertical)
    if len(over) > 2 or any(vertical in names_in(side) for side in sides if vertical):
        return None
    places = _placed(slots) if vertical else _placed(scope.floor(over))
    floor = scope.filled(slots)[:2] if vertical else scope.filled(scope.floor(over))
    members = [
        Plotted(
            PlotKind.SURFACE,
            floor,
            "" if side is child else vertical,
            None if side is child else side,
            places=places,
        )
        for side, child in zip(sides, node.children, strict=True)
    ]
    return _family(node, PlotKind.SURFACES, floor, vertical, members)


def _pieces(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The members of a vector in space, each read alone in the variables it holds:
    `z = f`, an equation in two of x, y and z, a triple such as a row of a matrix of
    three columns, or anything else that is a surface or a curve by itself.

    Members that are vectors of such things are taken apart, to any depth, so the plot
    is a flat list of shapes. The numeric shapes among them are one plot together, so a
    polyhedron beside a surface is one name in the legend rather than one for each face.
    It comes last, since its parts take the colors that follow its own in the palette.
    A member that is no shape in space refuses the whole.

    Like plots that come one after another, each follows the axes of those before it.
    """
    found: list[tuple[Plotted, Node]] = []
    for child in node.children:
        held = names_in(child)
        inside = tuple(name for name in names if name in held)
        if child.kind is Kind.VECTOR and not _standing(child, bool(inside)):
            return None
        member = _read(child, inside, scope)
        if member is None:
            return None
        scope = scope.holding(member.places)
        if member.kind is PlotKind.SURFACES:
            drawn, written = member.node or child, member.written or child
            found += [
                (replace(one, node=side), each)
                for one, side, each in zip(
                    member.members, drawn.children, written.children, strict=True
                )
            ]
        else:
            found.append((member, child))
    numeric = [one for one in found if one[0].kind is PlotKind.POINTS]
    found = [one for one in found if one[0].kind is not PlotKind.POINTS]
    if len(numeric) > 1:
        # Each in a vector of its own, which keeps it the shape it is: straight in one
        # vector, two points would be a line and two lines a panel. One that comes from
        # an inner vector may be such a collection already, in its member's node.
        apart = tuple(
            replace(node, children=(member.node or each,)) for member, each in numeric
        )
        together = Plotted(PlotKind.POINTS, node=replace(node, children=apart))
        each = replace(node, children=tuple(each for _, each in numeric))
        numeric = [(together, each)]
    found += numeric
    members = [member for member, _ in found]
    vertical = next((member.vertical for member in members if member.vertical), "")
    written = replace(node, children=tuple(each for _, each in found))
    if written.children == node.children:
        return _family(node, PlotKind.SURFACES, names, vertical, members)
    plotted = _family(written, PlotKind.SURFACES, names, vertical, members)
    return replace(plotted, node=plotted.node or written, written=written)


def _standing(node: Node, variable: bool) -> bool:
    """Whether a vector in a vector can be a shape in space, or hold some, given whether
    it has any variables.

    Numbers are one only as triples. A pair of expressions is a point or a curve of the
    plane, and so nothing here, though by itself it is two surfaces in a 3D window."""
    if not variable:
        return _points(node, 3)
    return not (len(node.children) == 2 and all(_plain(child) for child in node.children))


def _member(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """One member of a vector in the plane, classified as it would be alone.

    Equations and inequalities are read in the vector's variables, so they share its
    axes, or in their own where the vector has more than the plane. An expression is
    read in the variables it holds, so `x^2` beside `y = 1/x` is a curve.
    """
    held = names_in(node)
    inside = tuple(name for name in names if name in held)
    shared = names if len(names) <= scope.size else inside
    for reading in (_solved, _equation, _region):
        plotted = reading(node, shared, scope)
        if plotted is not None:
            return plotted
    return _scalar(node, inside, scope) if _plain(node) else None


def _family(
    node: Node,
    kind: PlotKind,
    variables: tuple[str, ...],
    vertical: str,
    members: list[Plotted],
) -> Plotted:
    """A vector plotted member by member, with each member's drawn side in place."""
    drawn = None
    if any(member.node is not None for member in members):
        drawn = replace(
            node,
            children=tuple(
                child if member.node is None else member.node
                for child, member in zip(node.children, members, strict=True)
            ),
        )
    stripped = tuple(replace(member, node=None) for member in members)
    places: dict[str, int] = {}
    for member in members:
        places = {**member.places, **places}
    return Plotted(kind, variables, vertical, drawn, stripped, places=places)


def _plain(node: Node) -> bool:
    """Whether `node` is an expression rather than a vector, relation or statement."""
    return node.kind not in (Kind.VECTOR, Kind.REL, *COMBINATIONS)


def _component(node: Node) -> bool:
    """Whether `node` can be a coordinate of a point: a plain expression, not a
    statement or a string."""
    return _plain(node) and node.kind not in (
        Kind.ASSIGN,
        Kind.FUNDEF,
        Kind.STRING,
        Kind.DOMAIN,
    )


def _points(node: Node, size: int) -> bool:
    """Whether `node` is a point of `size` coordinates, `[a, b]` or `[a, b, c]`, or a
    vector of such, nested to any depth.

    In the plane, each innermost vector of points is drawn as its own line, which is
    how `ISOMETRICS` draws a surface as lines of points. For space, see
    `evaluate.figure`.
    """
    if node.kind is not Kind.VECTOR or not node.children:
        return False
    children = node.children
    if len(children) == size and all(_component(child) for child in children):
        return True
    return all(_points(child, size) for child in children)


def _scalar(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """One expression: in the plane a curve over its variable, and in space the surface
    it is the height of, over its two, constant along an axis that has none.

    Relations, statements and non-values (assignments, definitions, strings) are
    rejected.
    """
    if not _component(node) or len(names) > scope.size - 1:
        return None
    if scope.flat:
        return Plotted(PlotKind.CURVE, names)
    slots = scope.floor(names)
    # An axis named x, y or z may have its variable elsewhere in an equation.
    places = {name: at for name, at in _placed(slots).items() if name not in AXES}
    return Plotted(PlotKind.SURFACE, scope.filled(slots), places=places)


def preferences(settings: Settings) -> Prefer:
    """The sticky plot settings as a `Prefer` request for the host.

    Converts the store's words and integers (as written to the state file) to the
    host's booleans and pixel size.
    """
    return Prefer(
        grid=int(settings["PlotGrid"]),
        connected=settings["PlotPoints"] == "Connected",
        point_size=float(settings["PlotPointSize"]),
        wire=settings["PlotMesh"] == "Wire",
    )


def learned(preferences: Prefer) -> dict[str, str | int]:
    """Convert a host's reported `Prefer` back to settings values.

    The inverse of `preferences`, used when a plot window control changes.
    """
    return {
        "PlotGrid": int(preferences.grid),
        "PlotPoints": "Connected" if preferences.connected else "Discrete",
        "PlotPointSize": int(round(preferences.point_size)),
        "PlotMesh": "Wire" if preferences.wire else "Solid",
    }
