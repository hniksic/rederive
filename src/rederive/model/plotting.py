"""Classification of an expression into a plot kind, before anything is sent.

This is done app-side because the app needs the answer to build the request, and the
tree shape and free variables suffice, so no round trip is needed.

The variables come from `session.variables`, which resolves labels, assigned
variables and defined functions, so `#3` classifies by what it refers to. The rest
is read from the pure-Python `Node`, so this module is testable without an engine.

An expression has a reading in a 2D window and one in a 3D window, either possibly
none: `SIN(x)` is a curve in the plane and the surface `z = SIN(x)` in space, and
`x^2 + y^2 = 4` is a circle in the plane and a cylinder in space. The window the plot
goes to decides which is drawn. Where no window is open, the expression chooses, by
the rules of section 5's table, first match wins. The reading in the plane is in
Cartesian coordinates; a polar window reads it in its own (see `Plot.reread`).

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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial

from rederive.model.expr import Kind, Node
from rederive.model.settings import Settings
from rederive.plot.model import names_in, solutions
from rederive.plot.protocol import (
    Member,
    Options,
    PlotKind,
    Prefer,
    WindowKind,
    dimension,
)

__all__ = ["Plotted", "Readings", "Unplottable", "classify", "learned", "preferences"]

#: Refusal for an expression with too many variables, named so the user knows
#: what to reduce.
TOO_MANY = "{text} depends on {names} - reduce to one or two variables"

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

#: The floor of a surface given as `z = f(x)`, `z = f(y)` or `z = c`.
FLOOR = ("x", "y")

#: The axes of space, among which an equation in two variables or fewer is a surface
#: in a 3D window, free along the axes it doesn't hold.
SPACE = ("x", "y", "z")

#: Both kinds of window, for the reading that chooses between them.
EITHER = frozenset(WindowKind)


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
    """

    kind: PlotKind
    variables: tuple[str, ...] = ()
    vertical: str = ""
    node: Node | None = None
    members: tuple[Plotted, ...] = ()
    written: Node | None = None

    @property
    def options(self) -> Options:
        """The classification as protocol options."""
        return Options(
            variables=self.variables,
            vertical=self.vertical,
            members=tuple(
                Member(member.kind, member.variables, member.vertical)
                for member in self.members
            ),
        )


@dataclass(frozen=True)
class Readings:
    """What an expression is in a 2D window and in a 3D window.

    At least one of `flat` and `solid` is there. `first` is the kind of window the
    expression opens where none is open.
    """

    flat: Plotted | None
    solid: Plotted | None
    first: WindowKind

    def reading(self, kind: WindowKind) -> Plotted | None:
        """The reading in a window of `kind`, if there is one."""
        return self.flat if kind is WindowKind.TWO_D else self.solid

    @property
    def chosen(self) -> Plotted:
        """The reading drawn where no window is open."""
        chosen = self.reading(self.first)
        assert chosen is not None
        return chosen

    @property
    def other(self) -> Plotted | None:
        """The reading in the kind of window the expression doesn't choose."""
        return self.solid if self.first is WindowKind.TWO_D else self.flat


@dataclass(frozen=True)
class _Scope:
    """What a reading may be: the kinds of window it may be drawn in, and whether
    names are free to be axes they don't appear in.

    `floor` says whether x and y are free to be the floor of `z = f(x)`, neither having
    a value, and `space` whether x, y and z are free to be the axes of an equation in
    two of them.
    """

    windows: frozenset[WindowKind]
    floor: bool
    space: bool

    def allows(self, plotted: Plotted | None) -> bool:
        """Whether `plotted` is a reading of this scope."""
        return plotted is not None and dimension(plotted.kind) in self.windows

    def only(self, kind: WindowKind) -> _Scope:
        """This scope narrowed to windows of `kind`."""
        return replace(self, windows=frozenset({kind}))


def classify(
    node: Node,
    variables: Sequence[str],
    text: str = "",
    relation: str | None = None,
    assigned: Callable[[str], bool] | None = None,
) -> Readings:
    """Classify `node` as a plot in each kind of window, given the variables the engine
    found in it.

    `relation`, from `session.relation`, is the relational operator a non-relation
    tree evaluates to: `IM(u = v)` is a call but plots as the equation. A tree
    written as a relation is classified as written, regardless of evaluation.

    `assigned` tells whether the session gives a name a value. Such a name is no
    variable, so it can't be an axis that `z = f(y)` adds to the variables it holds.

    Raises `Unplottable` if nothing fits in either kind of window, with the message for
    the message line.
    """
    names = tuple(variables)
    if node.kind is not Kind.REL and relation is not None:
        node = _as_relation(node, relation)

    def free(axes: tuple[str, ...]) -> bool:
        return assigned is None or not any(assigned(name) for name in axes)

    scope = _Scope(EITHER, floor=free(FLOOR), space=free(SPACE))
    chosen = _read(node, names, scope)
    if chosen is None:
        raise Unplottable(_refusal(names, text))
    first = dimension(chosen.kind)
    # In the plane, x and y are no floor, so `z = x^2` is the curve it is with z on the
    # vertical axis.
    flat = _read(node, names, replace(scope.only(WindowKind.TWO_D), floor=False))
    solid = _read(node, names, scope.only(WindowKind.THREE_D))
    if first is WindowKind.TWO_D:
        return Readings(chosen, solid, first)
    return Readings(flat, chosen, first)


def _read(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The first reading of `node` that `scope` allows, or None."""
    for reading in (
        _solved,
        _equation,
        _implicit,
        _region,
        _vector,
        _scalar,
        _spatial_equation,
        _height,
    ):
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


def _refusal(names: tuple[str, ...], text: str) -> str:
    if len(names) > 2:
        return TOO_MANY.format(text=text, names=", ".join(names))
    return NOT_A_PLOT.format(text=text)


def _solved(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """`z = f(x, y)` or `y = u(x)`: an equation solved for the vertical axis.

    The lone variable is the vertical axis and the others the abscissa or the floor,
    and what is drawn is the other side, so `y = 1/x` is the curve `1/x`, broken at its
    pole, rather than the zero contour of `y - 1/x`, which crosses zero there too. With
    two variables, the lone one must be the second in axis order: `x = 1/y` gives x
    as a function of y, which is drawn as an implicit curve. With three variables, it
    is the surface `x = f(y, z)`, `y = f(x, z)` or `z = f(x, y)`, before an equation
    in three variables is read as an implicit surface.

    With fewer variables, the names decide whether it is a curve or a surface: solved
    for z with only x, only y or neither on the other side, as in `z = y + 1`, `z = x^2`
    and `z = 5`, it is a surface over x and y where the scope's floor is free, while
    `w = v + 1` is a curve.
    """
    if len(names) not in (1, 2, 3):
        return None
    for name, other in solutions(node, names):
        axes = tuple(found for found in names if found != name)
        for plotted in _solutions(name, names, axes, other, scope.floor):
            if scope.allows(plotted):
                return plotted
    return None


def _solutions(
    name: str, names: tuple[str, ...], axes: tuple[str, ...], other: Node, floor: bool
) -> list[Plotted]:
    """The readings of an equation solved for `name`, in the order they are tried."""
    if len(names) == 3:
        return [Plotted(PlotKind.SURFACE, axes, name, other)]
    found = []
    if floor and name == "z" and set(axes) < set(FLOOR):
        found.append(Plotted(PlotKind.SURFACE, FLOOR, name, other))
    if len(names) == 2 and name == names[1]:
        found.append(Plotted(PlotKind.CURVE, axes, name, other))
    return found


def _equation(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """`u = v` in at most two variables: the zero contour of `u - v`."""
    if node.kind is not Kind.REL or node.value != "=" or len(names) > 2:
        return None
    return Plotted(PlotKind.IMPLICIT, names)


def _implicit(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """`u = v` in three variables: the implicit surface where `u - v` is zero, the 3D
    counterpart of the implicit curve. An inequality would be a solid region, which
    isn't drawn.
    """
    if node.kind is not Kind.REL or node.value != "=" or len(names) != 3:
        return None
    return Plotted(PlotKind.IMPLICIT_SURFACE, names)


def _spatial_equation(
    node: Node, names: tuple[str, ...], scope: _Scope
) -> Plotted | None:
    """`u = v` in at most two of x, y and z, in space: the surface where it holds, free
    along the axes it doesn't hold, so `y = x` is a plane and `x^2 + y^2 = 4` a
    cylinder."""
    if node.kind is not Kind.REL or node.value != "=" or len(names) > 2:
        return None
    if not scope.space or not set(names) <= set(SPACE):
        return None
    return Plotted(PlotKind.IMPLICIT_SURFACE, SPACE)


def _height(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """An expression `f` in x alone, y alone or neither, in space: the surface
    `z = f`, as `_solved` reads that equation."""
    if not _component(node) or not scope.floor or not set(names) < set(FLOOR):
        return None
    return Plotted(PlotKind.SURFACE, FLOOR)


def _region(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """An inequality, or a boolean combination of relations: a region."""
    if len(names) > 2:
        return None
    if node.kind in COMBINATIONS or (
        node.kind is Kind.REL and str(node.value) in INEQUALITIES
    ):
        return Plotted(PlotKind.REGION, names)
    return None


def _vector(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The interpretations of a vector, in the order they are tried.

    A pair of plain expressions is a point or a parametric curve, and in space three
    are a space curve or a parametric surface (see `_spatial`). Constant points, alone
    or in vectors nested to any depth, are a data plot: pairs in the plane, triples in
    space. A vector that holds vectors is in space all the shapes it holds (see
    `_pieces`). Otherwise each member is plotted as what it is (see `_members`).
    """
    if node.kind is not Kind.VECTOR or not node.children:
        return None
    children = node.children
    plain = [child for child in children if _plain(child)]
    flat = WindowKind.TWO_D in scope.windows
    solid = WindowKind.THREE_D in scope.windows
    if flat and len(children) == 2 and len(plain) == 2:
        if not names:
            return Plotted(PlotKind.DATA, names)
        if len(names) == 1:
            return Plotted(PlotKind.PARAMETRIC, names)
    spatial = _spatial(node, names) if solid else None
    if spatial is not None:
        return spatial
    if flat and not names and _points(node, 2):
        return Plotted(PlotKind.DATA, names)
    # A lone triple of numbers is a point in space, but in the plane it is three
    # curves, as any vector of expressions is, and the plane comes first.
    if solid and not (flat and plain) and not names and _points(node, 3):
        return Plotted(PlotKind.POINTS, names)
    if any(child.kind is Kind.VECTOR for child in children):
        return _pieces(node, names, scope.only(WindowKind.THREE_D)) if solid else None
    if len(children) < 2:
        return None
    return _members(node, names, scope)


def _spatial(node: Node, names: tuple[str, ...]) -> Plotted | None:
    """`[x, y, z]`: three plain expressions that together hold one or two variables.

    In one variable it is a space curve, and in two a parametric surface, as in Derive,
    whose help says that "a three element vector will be plotted as a single parametric
    expression, rather than three separate expressions". Together is what counts: in
    `[2, s, t]` or `[s, t, s^2 - t^2]` some components hold fewer variables or none.
    A constant triple is left to the readings of constants.
    """
    children = node.children
    if len(children) != 3 or not all(_component(child) for child in children):
        return None
    if len(names) == 1:
        return Plotted(PlotKind.SPACE_CURVE, names)
    if len(names) == 2:
        return Plotted(PlotKind.PARAMETRIC_SURFACE, names)
    return None


def _members(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """A vector of things to plot together, each classified as it would be alone.

    So `[x = 4, x - 6, x^2]` is a vertical line and two curves. Its members can share
    a 2D window if they are curves, implicit curves and regions, and the curves share
    one abscissa. Otherwise they are surfaces over one floor: `z = f(x, y)` or an
    expression in those two variables; a member in fewer variables is a surface that is
    constant along the others, as `x` is in `[x + y, x]`.

    Where `z = x^2` is a surface over x and y (see `_solved`) but its fellows can't all
    be, the vector is read in the plane: `[z = x^2, x = 1]` is a curve and a line.

    In space, a vector whose members share no floor is the surfaces its members are
    alone (see `_pieces`), so `[y = x, y = x^2]` is a plane and a parabolic cylinder.
    """
    found = _together(node, names, scope)
    if found is None and scope.floor:
        found = _together(node, names, replace(scope, floor=False))
    if found is None and WindowKind.THREE_D in scope.windows:
        found = _pieces(node, names, scope.only(WindowKind.THREE_D))
    return found


def _together(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The members of a vector in one 2D window or over one floor, as `_members`
    describes, or None where they fit neither the scope allows."""
    members = [_member(child, names, scope.floor) for child in node.children]
    if any(member is None for member in members):
        return None
    found = [member for member in members if member is not None]
    flat = _flat_family(node, names, found)
    if flat is not None and WindowKind.TWO_D in scope.windows:
        return flat
    if WindowKind.THREE_D in scope.windows:
        return _floored(node, names, found)
    return None


def _flat_family(
    node: Node, names: tuple[str, ...], found: list[Plotted]
) -> Plotted | None:
    """The members in one 2D window: curves, implicit curves and regions, the curves
    sharing one abscissa."""
    abscissas = {
        member.variables[0]
        for member in found
        if member.kind is PlotKind.CURVE and member.variables
    }
    if not all(member.kind in FLAT for member in found) or len(abscissas) > 1:
        return None
    variables = tuple(abscissas) or names
    found = [
        replace(member, variables=tuple(abscissas))
        if member.kind is PlotKind.CURVE
        else member
        for member in found
    ]
    return _family(node, PlotKind.FAMILY, variables, "", found)


def _floored(node: Node, names: tuple[str, ...], found: list[Plotted]) -> Plotted | None:
    """The members as surfaces over one floor."""
    floors = {member.variables for member in found if member.kind is PlotKind.SURFACE}
    if not floors and len(names) == 2:
        floors = {names}
    if len(floors) != 1:
        return None
    common = floors.pop()

    def standing(member: Plotted) -> bool:
        """Whether the member is a surface over the floor, or can be read as one."""
        if member.kind is PlotKind.SURFACE:
            return True
        # A plain expression, not `y = u(x)`, which is a curve in the plane.
        plain = member.kind is PlotKind.CURVE and member.node is None
        return plain and set(member.variables) <= set(common)

    if not all(standing(member) for member in found):
        return None
    vertical = next((member.vertical for member in found if member.vertical), "")
    found = [
        replace(member, kind=PlotKind.SURFACE, variables=common) for member in found
    ]
    return _family(node, PlotKind.SURFACES, common, vertical, found)


def _pieces(node: Node, names: tuple[str, ...], scope: _Scope) -> Plotted | None:
    """The members of a vector in space, each read alone in the variables it holds:
    `z = f`, an equation in two of x, y and z, a triple such as a row of a matrix of
    three columns, or anything else that is a surface or a curve by itself.

    Members that are vectors of such things are taken apart, to any depth, so the plot
    is a flat list of shapes. The numeric shapes among them are one plot together, so a
    polyhedron beside a surface is one name in the legend rather than one for each face.
    It comes last, since its parts take the colors that follow its own in the palette.
    A member that is no shape in space refuses the whole.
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


def _member(node: Node, names: tuple[str, ...], floor: bool) -> Plotted | None:
    """One member of a vector, classified as it would be alone.

    Solved equations and fields are read in the vector's variables, so they share its
    axes. An expression is read in the variables it holds, so `x^2` beside `y = 1/x` is
    a curve rather than a surface. A relation in more variables than a field has is no
    member of either kind.
    """
    scope = _Scope(EITHER, floor, space=False)
    for reading in (_solved, _equation, _region):
        plotted = reading(node, names, scope)
        if plotted is not None:
            return plotted
    if not _plain(node):
        return None
    held = names_in(node)
    return _scalar(node, tuple(name for name in names if name in held), scope)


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
    return Plotted(kind, variables, vertical, drawn, stripped)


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
    """One expression: a curve in one variable, a surface in two.

    Relations, statements and non-values (assignments, definitions, strings) are
    rejected.
    """
    if not _component(node):
        return None
    if len(names) <= 1:
        return Plotted(PlotKind.CURVE, names)
    if len(names) == 2:
        return Plotted(PlotKind.SURFACE, names)
    return None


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
