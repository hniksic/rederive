"""The backend-independent description of a plot: identity and appearance.

A `Plot` is an entry in a window's plot list: what to draw and its name. It holds no
drawing item (that belongs to the backend) and no samples (those belong to the sampler),
so a plot list can live without numpy, e.g. on the browser's main thread, while arrays
go directly from where they are computed to where they are drawn.

A plot is identified by `worksheet` and `label` together, so re-plotting `#3` replaces
its curve, while `#3` from another algebra overlay is a separate plot. The remaining
fields describe the expression (tree, context, variables) or its appearance (color,
data point style, surface wireframe).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import NamedTuple

from rederive.engine.context import Angle, Context
from rederive.model.expr import Kind, Node
from rederive.plot.protocol import SHAPES, SPATIAL, Add, Options, PlotKind
from rederive.syntax import ParseState
from rederive.syntax.names import GREEK_NAMES

__all__ = [
    "ANGLE",
    "AXES",
    "EXACT_LENGTH",
    "FIELDS",
    "FUNCTIONS",
    "PALETTE",
    "PAPER_PALETTE",
    "RADIUS",
    "SOLIDS",
    "SOLID_PALETTE",
    "SOLID_PAPER",
    "TURN_SPELLED",
    "Plot",
    "PolarCurve",
    "Spelled",
    "Surface",
    "aligned",
    "angular",
    "axis_names",
    "ends",
    "entered",
    "kept_ranges",
    "names_in",
    "naming",
    "offset_ticks",
    "pointed",
    "polar_axes",
    "reading",
    "roughly",
    "solutions",
    "turns",
    "written",
]

#: The curve palette, cycled in this order: bright colors for the dark canvas. Eight is
#: enough since more curves in one window are rare.
PALETTE = (
    "#ffffff",
    "#ffff55",
    "#ff55ff",
    "#ff5555",
    "#55ffff",
    "#55ff55",
    "#ffaa00",
    "#77bbff",
)

#: The palette for image exports, which use a white background: each color is the
#: corresponding one above, darkened to read on white.
PAPER_PALETTE = (
    "#000000",
    "#9a8000",
    "#b000b0",
    "#c00000",
    "#008080",
    "#008000",
    "#b06000",
    "#0040c0",
)

#: Surface colors: the curve palette rotated by one, because white, fine for curves,
#: is the worst color for a shaded surface.
SOLID_PALETTE = PALETTE[1:] + PALETTE[:1]
SOLID_PAPER = PAPER_PALETTE[1:] + PAPER_PALETTE[:1]

#: Maximum length of a plot's name in the legend, menus and status line. Longer names
#: (e.g. a data matrix) are truncated with an ellipsis; the full expression is in the
#: worksheet under the label.
NAME_WIDTH = 48
ELLIPSIS = "…"

#: Default size of a data point.
POINT_SIZE = 5.0

#: Default half-range of a parametric or polar plot's parameter: one full turn, in the
#: worksheet's angle unit, which closes most ordinary curves. The range fields can
#: change it.
DEFAULT_TURN = math.pi
DEFAULT_TURN_DEGREES = 180.0

#: The longest exact value a range field shows instead of its decimal (see `entered`):
#: room for `2π`, `-3π/2` or `1/360`.
EXACT_LENGTH = 8

#: An exact value a range end came to: the number, and the text a field writes it as,
#: or "" for none (see `entered`).
Spelled = tuple[float, str]

#: The exact values of the ends of a turn, the default range of a parameter.
TURN_SPELLED: tuple[Spelled, Spelled] = ((-DEFAULT_TURN, "-π"), (DEFAULT_TURN, "π"))

#: Kinds parametrized by the abscissa: the trace marker follows x, and features are
#: searched for on them.
FUNCTIONS = frozenset({PlotKind.CURVE, PlotKind.FAMILY})

#: Kinds evaluated over a grid rather than along a line, recomputed for the current
#: view.
FIELDS = frozenset({PlotKind.IMPLICIT, PlotKind.REGION})

#: How many parameters the kinds that have any are drawn over.
PARAMETERS = {PlotKind.PARAMETRIC_SURFACE: 2, PlotKind.SPACE_CURVE: 1}

#: Kinds drawn as a height over a rectangle, held by 3D windows. They are evaluated
#: over a grid like fields, as functions of two variables.
SOLIDS = frozenset({PlotKind.SURFACE, PlotKind.SURFACES})

#: The names of the axes, of which a plane has the first two.
AXES = ("x", "y", "z")

#: The names polar coordinates are read in, as in Derive: a variable named `r` is always
#: the radius, and a Greek letter, θ above all, always the angle. `ANGLE` also stands for
#: the angle of a field in one variable, which doesn't hold it.
RADIUS = "r"
ANGLE = "θ"


def angular(name: str) -> bool:
    """Whether `name` is always the angle in polar coordinates: a Greek letter."""
    return name in GREEK_NAMES


def polar_axes(
    names: Sequence[str], turned: tuple[str, str] = ("", "")
) -> tuple[str, str]:
    """The radius and the angle of an equation or inequality in polar coordinates,
    from its variables.

    `r` is the radius and a Greek letter the angle (see `RADIUS`). Otherwise the
    alphabetically first variable is the angle, as Derive's primary variable is, so
    `y - SIN(x) = 0` is `r = SIN(θ)`, as `y = SIN(x)` is. A lone variable is the
    radius unless it is Greek, so `x^2 = 4` is the circle that `x = 2` is (see
    `Plot.curve`). The coordinate a field doesn't hold is named `RADIUS` or `ANGLE`,
    which it doesn't hold either.

    `turned` are the variables the user made the angle and the radius, which decides
    between two that aren't told apart by `r` and Greek letters.
    """

    def rank(name: str) -> tuple[int, int, str]:
        kind = 0 if angular(name) else 2 if name == RADIUS else 1
        return kind, 0 if name == turned[0] else 2 if name == turned[1] else 1, name

    ordered = sorted(names[:2], key=rank)
    if len(ordered) == 2:
        return ordered[1], ordered[0]
    if ordered and rank(ordered[0])[:2] <= (1, 0):
        return RADIUS, ordered[0]
    return (ordered[0] if ordered else RADIUS), ANGLE


def names_in(node: Node) -> set[str]:
    """All names in `node`, including function heads.

    Including heads is harmless: callers only test whether a given variable is
    present.
    """
    found = {str(node.value)} if node.kind is Kind.NAME else set()
    for child in node.children:
        found |= names_in(child)
    return found


def solutions(node: Node, names: Sequence[str]) -> list[tuple[str, Node]]:
    """The ways `node` is an equation solved for one of the variables `names`: that
    variable alone on one side and absent from the other, paired with the other side,
    the left side's first.

    `y = SIN(x)` is solved for y, `x = 1` for x, and `x = y` for either.
    """
    if node.kind is not Kind.REL or node.value != "=" or len(node.children) != 2:
        return []
    left, right = node.children
    return [
        (str(side.value), other)
        for side, other in ((left, right), (right, left))
        if side.kind is Kind.NAME
        and str(side.value) in names
        and str(side.value) not in names_in(other)
    ]


class PolarCurve(NamedTuple):
    """A curve in polar coordinates, given as one coordinate in terms of the other.

    `expression` is in `variables`, the one variable that is the other coordinate, or
    none for a constant. It gives the radius as a function of the angle, `r = f(θ)`,
    unless `angle` is set, when it is `θ = f(r)`.
    """

    expression: Node
    variables: tuple[str, ...]
    angle: bool


def turns(context: Context, count: int) -> tuple[tuple[float, float], ...]:
    """The default ranges of `count` parameters: one turn each, in the angle unit of
    the worksheet the plot came from."""
    turn = DEFAULT_TURN_DEGREES if context.angle is Angle.DEGREE else DEFAULT_TURN
    return ((-turn, turn),) * count


def naming(label: str, text: str) -> str:
    """A plot's one-line name: the label, then as much of the expression as fits.

    `text` is the expression as rendered by the app; windows never render expressions
    themselves.
    """
    name = f"{label}  {text}" if label else text
    if len(name) <= NAME_WIDTH:
        return name
    return name[: NAME_WIDTH - len(ELLIPSIS)].rstrip() + ELLIPSIS


#: Format of numbers read off a plot: six decimals is precise enough to paste into the
#: algebra window and short enough to fit twice on a line.
FORMAT = "{:.6f}"


def reading(value: float) -> str:
    """Format a number for the status line: six decimals, or "undefined".

    Shared so that both backends produce the same text.
    """
    if not math.isfinite(value):
        return "undefined"
    return FORMAT.format(value)


def offset_ticks(
    values: Sequence[float], spacing: float, *, relative: bool = True
) -> list[str] | None:
    """Give tight ticks enough digits to tell them apart. Where the first
    label is guaranteed visible, show the rest as offsets to save space."""
    if len(values) < 2 or not spacing or abs(values[0]) < abs(spacing) * 1e5:
        return None
    base = float(values[0])
    digits = min(17, 2 + math.ceil(math.log10(abs(base)) - math.log10(abs(spacing))))
    if not relative:
        return [f"{v:.{digits}g}" for v in values]
    return [f"{base:.{digits}g}", *(f"{v - base:+.4g}" for v in values[1:])]


def roughly(value: float) -> str:
    """Format a number for a message about the view, without trailing zeros.

    Unlike readings, ranges don't need six decimals: `-5 ≤ x ≤ 5` is enough.
    """
    return f"{value:g}"


def written(value: float) -> str:
    """Format a number for a tick label or a message, short and exact.

    Whole numbers are written as integers, so `-5` rather than `-5.00000`. A field
    takes `entered` instead.
    """
    number = float(value)
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    return f"{number:g}"


def entered(value: float, span: float = 0.0, exact: str = "") -> str:
    """Format a number for a field that takes expressions.

    Short, as `written` is, but with enough digits to tell apart the two ends of a
    range `span` wide however far from zero it lies: the place of the last digit is
    below a hundred-thousandth of the span, finer than the rounding `forms.alike`
    forgives, so an unedited field reads back alike and a narrow range keeps two ends.
    Six significant digits otherwise. A number `written` would put in e-notation is
    written as the app writes a number in scientific notation, `2.5*10^-6`, since in
    Character mode `2.5e-06` would be `2.5*e - 6`.

    `exact` is the text of the exact value the number came to, if it has one (see
    `evaluate.bound`). The decimal is shown where it is that value itself, so a typed
    `3/10` shows 0.3; else the exact text where it is at most `EXACT_LENGTH` long, so
    `1/3` and `2π` show as they are; else the decimal.
    """
    decimal = _decimal(float(value), span)
    rational = _rational(exact)
    if not exact or (rational is not None and _rational(decimal) == rational):
        return decimal
    return exact if len(exact) <= EXACT_LENGTH else decimal


def _decimal(number: float, span: float) -> str:
    """`number` as `entered` writes it without an exact value."""
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    digits = 6
    if number and span > 0 and math.isfinite(span):
        lead = math.floor(math.log10(abs(number)))
        fine = math.floor(math.log10(span * 1e-5))
        digits = min(max(digits, lead - fine + 1), 17)
    text = f"{number:.{digits}g}"
    if "e" not in text:
        return text
    mantissa, power = text.split("e")
    sign = "-" if mantissa.startswith("-") else ""
    mantissa = mantissa.removeprefix("-")
    ten = f"10^{int(power)}"
    return f"{sign}{ten}" if mantissa == "1" else f"{sign}{mantissa}*{ten}"


def _rational(text: str) -> Fraction | None:
    """The value of a field's text that is a decimal or a fraction of integers, or
    None for any other text."""
    try:
        return Fraction(text)
    except ValueError:
        return None


def aligned(values: Sequence[float], exact: Sequence[Spelled]) -> tuple[Spelled, ...]:
    """The range ends `values` with the texts of their exact values: an end's text is
    that of the same place in `exact` if that came to the same number, else "". So a
    text lapses once its end is moved some other way, as by a zoom."""
    return tuple(
        (value, exact[at][1] if at < len(exact) and exact[at][0] == value else "")
        for at, value in enumerate(values)
    )


def ends(low: float, high: float, exact: Sequence[Spelled] = ()) -> tuple[str, str]:
    """The two ends of a range, formatted for fields with `entered`, each with the
    exact value in `exact` that it holds, if any (see `aligned`)."""
    span = abs(float(high) - float(low))
    (_, first), (_, second) = aligned((low, high), exact)
    return entered(low, span, first), entered(high, span, second)


def pointed(x: float, y: float) -> str:
    """The point under a trace marker, written for the worksheet as `[x, y]`.

    The clipboard, events and browser panes all use this same text.
    """
    return f"[{reading(x)}, {reading(y)}]"


@dataclass
class Plot:
    """One entry of a 2D window's plot list.

    Identified by `worksheet` and `label` together, so re-plotting `#3` replaces its
    curve while `#3` from another algebra overlay is a separate plot. `color` is kept
    across replacement, so a re-plotted curve keeps its color.
    """

    worksheet: int
    label: str
    text: str
    kind: PlotKind
    node: Node
    context: Context
    options: Options
    color: str = PALETTE[0]
    paper: str = PAPER_PALETTE[0]
    #: The error from the last sampling of this plot, if any.
    trouble: str = ""
    #: The parse state of the expression, used to parse bounds typed in the range fields.
    state: ParseState = field(default_factory=ParseState)
    #: The current parameter range, and bounds typed in the range fields that are yet
    #: to be evaluated (as expressions, since the user may type `-π`), a low and a high
    #: one per parameter.
    trange: tuple[float, float] = (-DEFAULT_TURN, DEFAULT_TURN)
    bounds: tuple[Node, ...] | None = None
    #: The exact values the ends of the parameter ranges came to, in order (see
    #: `aligned`).
    spelled: tuple[Spelled, ...] = TURN_SPELLED
    #: Data plot style, set from the request and sticky preferences when the plot is
    #: added, and changed from its right-click menu.
    connected: bool = False
    point_size: float = POINT_SIZE
    #: Whether the expression is evaluated anew at each point (see `Add.pointwise`).
    pointwise: bool = False
    #: Whether the plot is read in polar coordinates, which are those of the window it
    #: is in (see `reread`).
    polar: bool = False
    #: The values of the plot's sliders, one per name in `options.sliders`, which the
    #: window's sliders set.
    slider_values: tuple[float, ...] = ()
    #: The request the plot was made from, as it was read, for reading its expression
    #: over other variables.
    source: Add | None = None

    @property
    def named(self) -> str:
        """The plot's name in the legend and the status line."""
        return naming(self.label, self.text)

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the plot's expression that have no value: those it is drawn over
        and those of its sliders. A member of a vector has all of the vector's."""
        subject = None if self.source is None else self.source.subject
        if subject is None:
            return (*self._drawn, *self.options.sliders)
        return subject.variables

    @property
    def _drawn(self) -> tuple[str, ...]:
        """The names the options have for what the plot is drawn over, which may hold
        some that its expression doesn't."""
        vertical = self.options.vertical
        names = self.options.variables
        return (*names, vertical) if vertical and vertical not in names else names

    @property
    def on_axes(self) -> tuple[str, ...]:
        """The variable of the expression on each axis, horizontal first and the
        vertical one last, or in polar coordinates the angle and then the distance; ""
        for an axis that none of them is on. Empty for a plot that has no axes, such as
        a parametric curve."""
        names = self._axial
        if self.source is None or self.source.subject is None:
            return names
        held = set(self.source.subject.variables) - set(self.source.options.sliders)
        return tuple(name if name in held else "" for name in names)

    def gives_way(self, name: str, at: int) -> str | None:
        """The variable whose place `name` takes if it is put on axis `at`, counted as in
        `on_axes`: "" if none is there, and None if the plot can't have it there.

        The height of a plain expression is its value, which no variable is. In polar
        coordinates its one variable is the angle, or the distance if it is r, and `r`
        and Greek letters are what they always are in an equation too.
        """
        names = self.on_axes
        if not 0 <= at < len(names):
            return None
        if not self.equated:
            if self.polar:
                return max(names) if at == (name == RADIUS) else None
            return names[at] if at < len(names) - 1 else None
        if self.polar:
            other = names[at] if names[1 - at] == name else names[1 - at]
            turned = (name, "") if at == 0 else ("", name)
            pair = tuple(one for one in (name, other) if one)
            if polar_axes(pair, turned)[1 - at] != name:
                return None
        return names[at]

    @property
    def equated(self) -> bool:
        """Whether the plot is of an equation or an inequality, whose variables are on
        all the axes, rather than the value of an expression over some of them."""
        if self.kind is PlotKind.POLAR:
            return bool(self._solved)
        fields = self.kind in FIELDS or self.kind is PlotKind.IMPLICIT_SURFACE
        return fields or bool(self.options.vertical)

    def spare(self, at: int) -> bool:
        """Whether the plot can do without its variable on axis `at`: it has another to
        be drawn over, besides the height, or gives its height without any."""
        names = self.on_axes
        height = self.options.vertical or (self.equated and self._solved)
        rest = {name for axis, name in enumerate(names) if axis != at} - {"", height}
        return bool(rest) or (
            at < len(names) - 1 and bool(height) and self.node.kind is Kind.NAME
        )

    @property
    def _axial(self) -> tuple[str, ...]:
        """The name along each axis (see `on_axes`), whether or not the expression holds
        it, "" for the vertical axis of a plain expression."""
        if self.kind in FIELDS:
            first, second = self.axes
            return (second, first) if self.polar else (first, second)
        if self.kind is PlotKind.POLAR:
            curve = self.curve
            over, value = (*curve.variables, "")[0], self._solved or ""
            return (value, over) if curve.angle else (over, value)
        if self.kind in FUNCTIONS:
            return (*self.options.variables, "")[0], self.options.vertical
        return ()

    @property
    def _solved(self) -> str:
        """The variable the plot's equation is solved for, or ""."""
        found = solutions(self.node, self.options.variables)
        return found[0][0] if found else self.options.vertical

    @property
    def parameters(self) -> tuple[str, ...]:
        """The names of the parameters of a plot that has any, which are on no axis: the
        one of a parametric curve."""
        return (self.variable,) if self.kind is PlotKind.PARAMETRIC else ()

    @property
    def variable(self) -> str:
        """The variable the plot is parametrized by, defaulting to `x`.

        This is the abscissa of a function, the parameter of a parametric pair, or the
        angle of a polar curve.
        """
        names = self.options.variables
        return names[0] if names else self._unused("x")

    def _unused(self, *names: str, other: str = "") -> str:
        """A name for a variable the expression doesn't hold: the first of `names`, or
        else letter, that is none of its variables or sliders, nor `other`."""
        taken = (*self.options.variables, *self.options.sliders, other)
        letters = "xyztuvwabcdefghijklmnopqrs"
        return next(name for name in (*names, *letters) if name not in taken)

    @property
    def arguments(self) -> tuple[str, ...]:
        """The variables the plot's closure takes, in order: those it is drawn over,
        and then its sliders, set to `slider_values` (see `evaluate.slid`)."""
        names = self.options.variables
        if self.kind in FIELDS or self.kind in SOLIDS:
            names = self.axes
        elif self.kind is PlotKind.POLAR:
            names = self.curve.variables or (self._unused("t"),)
        elif self.kind is PlotKind.PARAMETRIC:
            names = names or (self._unused("t"),)
        elif self.kind in FUNCTIONS:
            names = (self.variable,)
        elif self.kind in (PlotKind.DATA, PlotKind.POINTS):
            names = ()
        return (*names, *self.options.sliders)

    @property
    def parameter(self) -> str:
        """The status line's name for the value the marker moves along.

        A polar curve names the coordinate, θ or r, whatever the expression's variable,
        to avoid showing e.g. `x = 0.50   x = 0.11` for both the angle and the abscissa.
        """
        if self.kind is PlotKind.POLAR:
            return RADIUS if self.curve.angle else ANGLE
        return self.variable

    @property
    def coordinate(self) -> str:
        """The coordinate a polar curve's expression gives, r or θ."""
        return ANGLE if self.curve.angle else RADIUS

    @property
    def curve(self) -> PolarCurve:
        """The polar curve this plot is, if its kind is `POLAR`.

        It is an expression, whose value is the radius and whose variable is the angle,
        or an equation solved for one variable, `s = f(t)`, whose other side is the
        radius as a function of t, the angle, as Derive reads both. A variable named
        `r` is the radius whatever its place (see `RADIUS`), so `f(r)` and `s = f(r)`
        are the angle as a function of r, and so is `θ = f(t)`, which names the angle.

        The user can turn an equation around (see `Options.turned`): with s made the
        angle or t the radius, `s = f(t)` is the angle as a function of the radius.
        """
        names = self.options.variables
        found = solutions(self.node, names)
        if found:
            name, expression = found[0]
            variables = tuple(other for other in names if other != name)
        else:
            name, expression, variables = self.options.vertical, self.node, names[:1]
        if name and variables:
            angle = polar_axes((name, *variables), self._turned(name))[1] == name
        else:
            angle = RADIUS in variables or angular(name)
        return PolarCurve(expression, variables, angle)

    def _turned(self, solved: str) -> tuple[str, str]:
        """What the user made the angle and the radius, or if nothing of the plot's
        equation, solved for `solved`, that as the radius, or a Greek letter as the
        angle."""
        turned = self.options.turned
        if {solved, *self.options.variables} & {*turned} - {""}:
            return turned
        return (solved, "") if angular(solved) else ("", solved)

    def reread(self, polar: bool) -> None:
        """Read the plot in polar or in Cartesian coordinates, as its window is.

        Every plot is drawn in the window's coordinates, the kind of most staying what
        it is. In polar coordinates, a function curve, and an implicit curve whose
        equation is solved for one variable, is a polar curve, read as `curve` says,
        and in Cartesian coordinates it is again what it was.
        """
        self.polar = polar
        solved = bool(solutions(self.node, self.options.variables))
        if polar and (
            self.kind is PlotKind.CURVE or (self.kind is PlotKind.IMPLICIT and solved)
        ):
            self.kind = PlotKind.POLAR
        elif not polar and self.kind is PlotKind.POLAR:
            self.kind = PlotKind.IMPLICIT if solved else PlotKind.CURVE

    @property
    def abscissa(self) -> str:
        """The name this plot suggests for the horizontal axis, or "" for none.

        Parametric and data plots return "", letting a function in the same window name
        the axis, and so does every plot read in polar coordinates, which have no axis
        a variable could name.
        """
        if self.polar:
            return ""
        if self.kind in FUNCTIONS:
            return self.variable
        if self.kind in FIELDS:
            return self.axes[0]
        return ""

    @property
    def axes(self) -> tuple[str, str]:
        """The two variables a field plot is evaluated over, horizontal first, or in
        polar coordinates the radius first (see `polar_axes`).

        An equation in one variable still needs two: `y = 3` is a horizontal line and
        `x = 3` a vertical one. `Options.axes` has them; without it, the lone variable
        is paired with another from the worksheet's variable order, and the two are
        arranged in that order.
        """
        names = self.options.variables
        if self.polar:
            radius, angle = polar_axes(names, self.options.turned)
            radius = radius if radius in names else self._unused(radius)
            angle = angle if angle in names else self._unused(angle, other=radius)
            return radius, angle
        if len(names) >= 2:
            return names[0], names[1]
        if self.options.axes:
            return self.options.axes[0], self.options.axes[1]
        order = list(self.context.order)
        lone = names[0] if names else self._unused("x")
        other = self._unused(*order[:2], "y", other=lone)
        if lone in order and other in order and order.index(other) < order.index(lone):
            return other, lone
        return lone, other


@dataclass
class Surface(Plot):
    """One entry of a 3D window's plot list.

    Adds wireframe display and visibility. (A 2D plot's visibility is kept by its
    drawing item instead.)

    A parametric surface or a space curve also has its parameters' ranges, which
    belong to it rather than to the window: `ranges` holds the ones last sampled over,
    one per parameter, and is empty until then, when `limits` gives the default.
    Typed bounds wait in `bounds`, as for a 2D parametric curve.

    An implicit surface's three variables are its axes, the third the vertical one.
    """

    color: str = SOLID_PALETTE[0]
    paper: str = SOLID_PAPER[0]
    #: Whether to draw this surface as a wireframe rather than shaded. The toolbar's
    #: `mesh` box sets it for every surface, and the legend's right-click menu for one.
    wire: bool = False
    hidden: bool = False
    ranges: tuple[tuple[float, float], ...] = ()
    spelled: tuple[Spelled, ...] = TURN_SPELLED * 2

    @property
    def visible(self) -> bool:
        return not self.hidden

    @property
    def spatial(self) -> bool:
        """Whether this is drawn as points in space: a parametric surface, a space
        curve or a numeric shape, rather than a height over the floor."""
        return self.kind in SPATIAL

    @property
    def shape(self) -> bool:
        """Whether this is a shape in space, drawn at one scale on all three axes: a
        parametric surface, a space curve, a numeric shape or an implicit surface."""
        return self.kind in SHAPES

    @property
    def implicit(self) -> bool:
        """Whether this is an implicit surface, which is sampled over the box."""
        return self.kind is PlotKind.IMPLICIT_SURFACE

    @property
    def parameters(self) -> tuple[str, ...]:
        """The names of a parametric surface's two parameters or a space curve's one;
        nothing else has any."""
        count = PARAMETERS.get(self.kind, 0)
        names = self.options.variables
        return tuple(names[:count]) + ("s", "t")[len(names[:count]) : count]

    @property
    def limits(self) -> tuple[tuple[float, float], ...]:
        """The ranges of the parameters: the last sampled, or else one turn each."""
        return self.ranges or turns(self.context, len(self.parameters))

    @property
    def colors(self) -> tuple[str, ...]:
        """The colors of the plot's parts: the palette from the plot's own color on. Only
        a numeric shape has more than one part (see `surface.Drawing`)."""
        return _cycled(SOLID_PALETTE, self.color)

    @property
    def papers(self) -> tuple[str, ...]:
        """The colors of the plot's parts on paper."""
        return _cycled(SOLID_PAPER, self.paper)

    @property
    def _axial(self) -> tuple[str, ...]:
        if self.kind is PlotKind.SURFACE:
            return (*self.axes, self.options.vertical)
        return (*self.axes, self.vertical) if self.implicit else ()

    @property
    def arguments(self) -> tuple[str, ...]:
        """The variables the closure takes, in order (see `Plot.arguments`): a
        surface's axes or a shape's parameters, and then the sliders."""
        if self.kind in PARAMETERS:
            return (*self.parameters, *self.options.sliders)
        return super().arguments

    @property
    def axes(self) -> tuple[str, str]:
        """The two horizontal variables, in axis order."""
        names = self.options.variables
        if len(names) >= 2:
            return names[0], names[1]
        return (names[0] if names else "x"), "y"

    @property
    def vertical(self) -> str:
        """The vertical axis name: from the expression, as in `z = x^2 + y^2`, or an
        implicit surface's third variable, or `z`."""
        names = self.options.variables
        if self.options.vertical or len(names) < 3:
            return self.options.vertical or "z"
        return names[2]


def _cycled(palette: tuple[str, ...], color: str) -> tuple[str, ...]:
    """`palette` from `color` on, around its end."""
    start = palette.index(color) if color in palette else 0
    return (color, *palette[start + 1 :], *palette[:start])


def kept_ranges(
    existing: Surface, replacing: Surface, again: bool = False
) -> tuple[tuple[tuple[float, float], ...], tuple[Spelled, ...]]:
    """The parameter ranges a replotted surface starts with, and their exact values:
    those it replaces, if both are parametric in as many parameters, so replotting
    doesn't undo typed ranges. In an expression read `again`, whose names mean the same
    as before, a range belongs to its parameter, and a new one has the default."""
    if again and existing.ranges and replacing.parameters != existing.parameters:
        known = {
            name: (existing.ranges[at], existing.spelled[2 * at : 2 * at + 2])
            for at, name in enumerate(existing.parameters)
        }
        found = [
            known.get(name, (turn, TURN_SPELLED))
            for name, turn in zip(replacing.parameters, replacing.limits, strict=True)
        ]
        spelled = tuple(end for _, both in found for end in both)
        return tuple(ends for ends, _ in found), spelled
    if existing.spatial and replacing.spatial and existing.kind is replacing.kind:
        return existing.ranges, existing.spelled
    return replacing.ranges, replacing.spelled


def axis_names(plots: Sequence[Plot], count: int) -> tuple[tuple[str, ...], ...]:
    """The variables on each of the `count` axes of a window, over all its plots.

    An axis that no variable is on goes by its own name, x, y or z, or θ and r in polar
    coordinates, unless that means something else in the window: a number, or a variable
    on another axis. The parameters of a parametric plot name no axis, and a numeric
    shape has no names, so a 3D window holding only those has the axes x, y and z. The
    vertical axis of a plane has no name of its own where it is only the value of
    expressions, and neither has any axis where there are just parametric plots.
    """
    found: list[list[str]] = [[] for _ in range(count)]
    held: set[str] = set()
    polar = any(plot.polar for plot in plots)
    own = (ANGLE, RADIUS) if polar else AXES[:count]
    free = [polar or count == 3] * count
    for plot in plots:
        names = plot.on_axes
        held |= {*names, *plot.options.sliders}
        for at, name in enumerate(names):
            if name and name not in found[at]:
                found[at].append(name)
            free[at] = free[at] or at == 0 or plot.kind in FIELDS
    # The letter of an axis along which nothing varies was passed over for another where
    # it stands for something the plots don't hold, such as a name with a value.
    passed = {
        at
        for plot in plots
        for at, name in enumerate(plot._axial)
        if name and not plot.on_axes[at] and name != own[at]
    }
    return tuple(
        tuple(names)
        or ((own[at],) if free[at] and at not in passed and own[at] not in held else ())
        for at, names in enumerate(found)
    )
