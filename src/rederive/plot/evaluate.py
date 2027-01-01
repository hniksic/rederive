"""Numeric evaluation of plotted expressions: closures, samplers and grids.

Pure numpy functions with no Qt, so the many corner cases can be tested without a
screen. Everything here runs on the host's sampling thread, never the Qt thread.

Three ideas shape the module.

An expression is converted *once*. The tree goes through the engine's pre-pass and
converter into a lambdified closure kept for the life of the curve, so resampling on
zoom costs microseconds and never calls sympy. Where numpy and scipy can't evaluate a
head (e.g. `POLYLOG(3, x)`), mpmath or sympy is used point by point, so anything that
can be approximated can be plotted. That fallback is only reached after the fast path
fails, and is gated by a probe, so it costs nothing otherwise.

Everything is evaluated in the complex plane and masked back to the reals. `SQRT(x)`
over a range including negative x is a curve that starts at zero, not an error:
evaluating in `complex128` and keeping values with negligible imaginary parts draws
exactly the real part of the graph. Masking isn't silent: a curve with no finite point
in view says so on the status bar.

Sampling is adaptive in *screen* space. A midpoint's deviation from its chord is
measured in pixels after the view transform, so every curve is sampled to the same
visible accuracy. This also enables the discontinuity guard: if refinement reaches
subpixel width with the samples still far apart, and bisection didn't reduce the gap,
it found a jump, which gets a NaN so no stroke is drawn across it. The last condition
distinguishes jumps from steep slopes, since bisecting a slope halves its height; so
`x·SIN(x)` zoomed out until it oscillates faster than the pixels is drawn as a band.

There are separate samplers for functions and parametric curves, because for the
latter a midpoint's error is a distance in the plane rather than a height, and an
interval is narrow when its ends land on the same pixel rather than when its
parameters are close. Otherwise (tolerance, depth cap, gaps at jumps) they work the
same. A space curve is sampled the same way in space, where there are no pixels until
the box is known, so distances are measured against the curve's own size instead.

A variable with a slider is a further argument of the closure, after those the plot is
sampled over, and `slid` fills in the values the sliders have. So moving one samples the
same closure again and converts nothing, and a closure kept with its samples goes on
giving the curve as it was drawn.

`features` finds roots and extrema on the drawn samples and then refines them on the
closure, so they are accurate to full precision rather than to a pixel.

An expression that is no closed form (a function defined by a program whose flow
depends on the variable, a built-in that only computes on numbers, a `RANDOM` draw; see
`engine.plot_form`) has no closure to convert. It is evaluated anew at each point by
the engine, programs running, at the cost of a fraction of a millisecond or more per
point where numpy takes nanoseconds. The same samplers use it through the same calling
convention, with a time limit per sampling (`POINTWISE_SECONDS`) and cancellation between
points when a new view supersedes the sampling.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from rederive.engine.context import Context
from rederive.model.expr import Kind, Node
from rederive.plot.contour import contour
from rederive.plot.model import SOLID_PALETTE, Spelled
from rederive.plot.session import cancelled

__all__ = [
    "CROSSING",
    "INITIAL_POINTS",
    "MAXIMUM",
    "MAX_DEPTH",
    "MINIMUM",
    "ROOT",
    "Boundary",
    "Cancelled",
    "Feature",
    "Located",
    "Sampled",
    "Unplottable",
    "bound",
    "budgeted",
    "closure",
    "difference",
    "features",
    "figure",
    "finite_fraction",
    "grid_boundary",
    "grid_eval",
    "implicit",
    "mask",
    "number",
    "pair",
    "parts",
    "placed",
    "points",
    "polar_curve",
    "polar_field",
    "polar_points",
    "sample_adaptive",
    "sample_curve",
    "sample_space",
    "shapes",
    "slid",
    "spatial",
    "table",
    "volume_eval",
]

#: How small a value's imaginary part must be, relative to its magnitude, to count as
#: real: loose enough to absorb rounding, tight enough to drop truly complex values.
REAL_TOLERANCE = 1e-9

#: Points in the initial uniform pass, enough to show the curve's outline at once
#: without making slow expressions much slower.
INITIAL_POINTS = 129

#: Maximum bisection depth. Twelve levels shrink an initial interval to 1/4096, which
#: is subpixel on any canvas.
MAX_DEPTH = 12

#: How far in pixels a midpoint may deviate from its chord before the interval is
#: bisected: below what is visible, above floating-point noise.
TOLERANCE_PX = 0.25

#: Interval width in pixels below which refinement stops, as both samples fall in the
#: same pixel column.
NARROWEST_PX = 0.25

#: Height in pixels of an unrefinable interval that makes it a discontinuity. Poles
#: meet it.
JUMP_PX = 8.0

#: Fraction of its height one half of a bisected interval must keep to still count as
#: a jump. A discontinuity keeps all of it in one half however finely it is cut, while
#: a slope splits it between the halves.
HELD_FRACTION = 0.75

#: Maximum samples per curve. Ordinary expressions never come near it; it stops
#: pathological ones from exhausting memory.
MAX_POINTS = 20001

#: How many points to probe the exact evaluators at before giving up on them. One isn't
#: enough, since a single point could be a pole. Spread across the sample, a few points
#: settle it cheaply.
PROBE_POINTS = 8

#: Seconds one sampling of an expression evaluated point by point may take. Ordinary
#: programs take well under a millisecond a point, so a curve takes a second at most;
#: one that takes longer is stopped and said to be too slow, rather than keep the
#: sampling busy for minutes.
POINTWISE_SECONDS = 30.0

#: How many points of a sampling evaluated point by point must all run past the step
#: limit for the expression to be taken as one that ends nowhere.
ENDLESS_POINTS = 8

#: Why a sampling evaluated point by point was stopped.
TOO_SLOW = (
    "evaluating it point by point took over {seconds:g} s, so it was stopped"
    " - try a narrower range"
)
ENDLESS = "its program ran past {steps} steps at every point tried"


#: Two closures of one parameter: the coordinates of a parametric or polar curve, or
#: the points of the plane they place.
Pair = tuple[Callable[..., np.ndarray], Callable[..., np.ndarray]]


class Unplottable(Exception):
    """The expression can't be evaluated numerically.

    Raised by `closure` for failures before the first sample: an operator with no
    numeric meaning, a failed conversion, or a failed lambdify. The host reports it
    as an event for the curve.
    """


def closure(
    node: Node, context: Context, variables: Sequence[str] = (), pointwise: bool = False
) -> Callable[..., np.ndarray]:
    """A numeric function of `variables` for the expression `node`.

    The engine's `evaluated` first resolves labels, assigned variables and defined
    functions, so plotting `#3` or `f(x)` plots what they mean in the worksheet.

    The result maps arrays to an array of the same shape: real where the value is real
    and finite, NaN elsewhere. It never raises, since an exception mid-sampling would
    lose the whole curve: a failed vectorized call is retried point by point, a failed
    point is evaluated by sympy, and a point sympy can't evaluate is NaN.

    With `pointwise`, `node` is evaluated anew at each point instead (see the module).
    Such a function raises only when it is no longer wanted or out of time.
    """
    if pointwise:
        return _Pointwise(_batch([node], context, variables))
    return _lambdified(_converted(node, context), variables)


def difference(
    node: Node, context: Context, variables: Sequence[str] = (), pointwise: bool = False
) -> Callable[..., np.ndarray]:
    """`u - v` as a function, for the implicit plot of the equation `u = v`.

    An implicit curve is the zero contour of the difference, which gives marching
    squares the scalar field it needs. Evaluated `pointwise`, the sides of an equation
    written as one are evaluated in turn, since the equation itself would be decided.
    """
    if pointwise:
        if node.kind is Kind.REL and len(node.children) == 2:
            batch = _batch(node.children, context, variables)
            return _Pointwise(batch, lambda values: values[0] - values[1])
        return _Pointwise(_batch([node], context, variables))
    expression = _converted(node, context)
    sides = (getattr(expression, "lhs", None), getattr(expression, "rhs", None))
    if sides[0] is not None and sides[1] is not None:
        expression = sides[0] - sides[1]
    return _lambdified(expression, variables)


def mask(
    node: Node, context: Context, variables: Sequence[str] = (), pointwise: bool = False
) -> Callable[..., np.ndarray]:
    """A boolean per point, for the shaded region of an inequality.

    Unlike everything else here, this is evaluated on real inputs, since `x > 0`
    raises for complex x. Points where the result isn't a truth value are false.
    """
    if pointwise:
        inside: Callable[..., np.ndarray] = _Pointwise(_batch([node], context, variables))
    else:
        inside = _lambdified(_converted(node, context), variables, real=True)

    def truth(*arguments: np.ndarray) -> np.ndarray:
        values = inside(*arguments)
        return np.asarray(np.nan_to_num(values, nan=0.0) > 0.5, dtype=bool)

    return truth


def pair(
    node: Node, context: Context, variables: Sequence[str] = (), pointwise: bool = False
) -> Pair:
    """The two closures of a parametric pair `[x(t), y(t)]`, converted together once.

    Evaluated `pointwise`, the two are evaluated together at each point, once for both.
    """
    first, second = parts(node, context, variables, 2, pointwise)
    return first, second


#: Words for the number of components a parametric plot needs, for its refusal.
COUNTED = {2: "two", 3: "three"}


def parts(
    node: Node,
    context: Context,
    variables: Sequence[str],
    count: int,
    pointwise: bool = False,
) -> tuple[Callable[..., np.ndarray], ...]:
    """The closures of the `count` components of a vector, converted together once.

    These are the coordinates of a parametric pair `[x(t), y(t)]` or of a point in
    space `[x, y, z]`. Evaluated `pointwise`, the components are evaluated together at
    each point, once for all of them.
    """
    from rederive.engine.vectors import Vector

    refusal = f"a parametric plot needs {COUNTED.get(count, count)} expressions"
    if pointwise:
        if node.kind is not Kind.VECTOR or len(node.children) != count:
            raise Unplottable(refusal)
        batch = _batch(node.children, context, variables)
        return tuple(
            _Pointwise(batch, lambda values, at=at: values[at]) for at in range(count)
        )
    expression = _converted(node, context)
    if not isinstance(expression, Vector):
        raise Unplottable(refusal)
    elements = list(expression.args)
    if len(elements) != count or any(isinstance(e, Vector) for e in elements):
        raise Unplottable(refusal)
    return tuple(_lambdified(element, variables) for element in elements)


class Slid:
    """A closure with its last arguments, the variables that have sliders, given."""

    def __init__(self, closure: Callable[..., Any], values: Sequence[float]) -> None:
        self.closure = closure
        self.values = tuple(values)

    def __call__(self, *arguments: Any) -> Any:
        return self.closure(*arguments, *self.values)


def slid(made: Any, values: Sequence[float]) -> Any:
    """Bind the current slider values, replacing any bindings on a cached closure."""
    if made is None:
        return None
    if isinstance(made, tuple):
        return tuple(slid(one, values) for one in made)
    if isinstance(made, Located):
        return Located([slid(one, values) for one in made.closures])
    if isinstance(made, Slid):
        made = made.closure
    return Slid(made, values) if values else made


class Located:
    """The point `[x, y, z]` of a parametric surface or a space curve, as one function.

    Given the parameters' arrays, it returns the points stacked along a last axis of
    three. A point with any coordinate non-real is not on the plot, so all three of its
    coordinates are NaN, and a NaN in one place means a hole or a gap.
    """

    def __init__(self, closures: Sequence[Callable[..., np.ndarray]]) -> None:
        self.closures = tuple(closures)

    def __call__(self, *arguments: np.ndarray) -> np.ndarray:
        values = [
            np.asarray(closure(*arguments), dtype=np.float64)
            for closure in self.closures
        ]
        shape = np.broadcast(*values, *arguments).shape
        stacked = np.stack([np.broadcast_to(value, shape) for value in values], -1)
        stacked[~np.isfinite(stacked).all(axis=-1)] = np.nan
        return stacked


def spatial(
    node: Node, context: Context, variables: Sequence[str] = (), pointwise: bool = False
) -> Located:
    """The point function of a three-vector `[x, y, z]` in its parameters."""
    return Located(parts(node, context, variables, 3, pointwise))


def polar_curve(f: Callable[..., np.ndarray], angle: bool = False) -> Pair:
    """The polar coordinates `[r, θ]` of a polar curve as a pair over its parameter:
    `[f(t), t]` for `r = f(θ)`, or `[t, f(t)]` for `θ = f(r)` if `angle`."""

    def itself(t: np.ndarray) -> np.ndarray:
        return np.asarray(t, dtype=np.float64)

    return (itself, f) if angle else (f, itself)


def placed(pair: Pair, polar: bool, degrees: bool = False) -> Pair:
    """A pair of coordinates over a parameter as points of the plane: as they are, or
    if `polar`, the radius and the angle `[r, θ]` of each point.

    The angle is measured in the worksheet's angle unit, as in Derive 6, so in degree
    mode it is converted to place the point. The expressions compute with it as a
    plain number: a `SIN(θ)` takes radians, in either mode. A negative radius places
    the point opposite its angle.
    """
    if not polar:
        return pair
    radius, angle = pair
    turn = np.pi / 180.0 if degrees else 1.0

    def horizontal(t: np.ndarray) -> np.ndarray:
        return radius(t) * np.cos(angle(t) * turn)

    def vertical(t: np.ndarray) -> np.ndarray:
        return radius(t) * np.sin(angle(t) * turn)

    return horizontal, vertical


def polar_points(
    radii: np.ndarray, angles: np.ndarray, degrees: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Data points `[r, θ]` placed in the plane, as `placed` places a curve's."""
    turn = np.pi / 180.0 if degrees else 1.0
    return radii * np.cos(angles * turn), radii * np.sin(angles * turn)


def polar_field(
    f: Callable[..., np.ndarray],
    degrees: bool = False,
    side: int = 0,
    opposite: bool = False,
) -> Callable[..., np.ndarray]:
    """Read `f(r, θ)` at points of the plane, on the grid and between its samples.

    A region takes the nonnegative radius, since allowing negative radii would
    make `r < 1` the whole plane. An implicit curve uses both representations in
    each half-plane (see `implicit`). The axis belongs to both halves, at the
    angle that continues each.
    """
    turn = 180.0 / np.pi if degrees else 1.0

    def field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        radius = np.hypot(x, y)
        angle = side * np.arctan2(np.abs(y), x) if side else np.arctan2(y, x)
        if opposite:
            return f(-radius, (angle - side * np.pi) * turn)
        return f(radius, angle * turn)

    return field


def implicit(
    f: Callable[..., np.ndarray],
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    nx: int,
    ny: int,
    polar: bool = False,
    degrees: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The zero contour of `f` as paths separated by gaps.

    In polar coordinates a point has two representations over one turn from -π
    to π, `[r, θ]` and `[-r, θ ± π]`. Both are needed to find every point of the
    curve: the rose `r = SIN(2*θ)` has four petals, two of them at negative r.
    The angle jumps across the negative x axis and the opposite angle across the
    positive one, so draw each half-plane separately to keep both continuous.
    """
    if not polar:
        return contour(*grid_eval(f, xrange, yrange, nx, ny), f)
    low, high = yrange
    pieces = []
    for side, bottom, top in ((1, max(low, 0.0), high), (-1, low, min(high, 0.0))):
        if top <= bottom:
            continue
        rows = max(2, round(ny * (top - bottom) / (high - low)))
        for opposite in (False, True):
            field = polar_field(f, degrees, side, opposite)
            grid = grid_eval(field, xrange, (bottom, top), nx, rows)
            pieces.append(contour(*grid, field))
    return np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])


class _Given:
    """Points given as numbers, as a function of the sliders their coordinates hold.

    `arranged` takes the expression's value apart, into how its points are arranged and
    the coordinates of all of them in order, and `put` makes the answer of the two, the
    coordinates being numbers then. A coordinate that holds a slider is compiled once,
    and the others are evaluated once. Evaluated `pointwise`, the expression is
    evaluated as a whole at each value of the sliders.

    The last answer is kept, since a picture asks for it again as it changes around it.
    """

    def __init__(
        self,
        node: Node,
        context: Context,
        sliders: Sequence[str],
        pointwise: bool,
        arranged: Callable[[Any], tuple[Any, list[Any]]],
        put: Callable[[Any, np.ndarray], Any],
    ) -> None:
        self._node, self._context = node, context
        self._sliders, self._pointwise = tuple(sliders), pointwise
        self._arranged, self._put = arranged, put
        self._made: tuple[Any, np.ndarray, list[Any]] | None = None
        self._last: tuple[tuple[float, ...], Any] | None = None

    def __call__(self, *values: float) -> Any:
        if self._last is None or self._last[0] != values:
            self._last = (values, self._at(values))
        return self._last[1]

    def _at(self, values: tuple[float, ...]) -> Any:
        if self._made is None or self._pointwise:
            whole = _constant(
                self._node, self._context, self._pointwise, self._sliders, values
            )
            arrangement, parts = self._arranged(whole)
            self._made = (arrangement, *self._compiled(parts))
        arrangement, numbers, moving = self._made
        numbers = numbers.copy()
        for places, closure in moving:
            numbers[places] = closure(*values)
        return self._put(arrangement, numbers)

    def _compiled(self, parts: list[Any]) -> tuple[np.ndarray, list[Any]]:
        """The coordinates that are numbers, and the closures of the others, each with
        the places it goes to."""
        from rederive.engine.plot_form import number_of

        # The same few numbers make up the points of most shapes, and an exact one is
        # slow to evaluate.
        known: dict[Any, complex] = {}
        moving: dict[Any, list[int]] = {}
        numbers = np.full(len(parts), np.nan, dtype=np.complex128)
        for place, part in enumerate(parts):
            if self._sliders and getattr(part, "free_symbols", None):
                moving.setdefault(part, []).append(place)
                continue
            found = known.get(part)
            if found is None:
                value = number_of(part)
                found = known[part] = complex(np.nan) if value is None else value
            numbers[place] = found
        return numbers, [
            (places, _lambdified(part, self._sliders)) for part, places in moving.items()
        ]


def points(
    node: Node, context: Context, pointwise: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The two columns of a constant matrix, as a data plot's x and y (see `table`)."""
    return table(node, context, (), pointwise)()


def table(
    node: Node, context: Context, sliders: Sequence[str] = (), pointwise: bool = False
) -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    """The two columns of a matrix as a function of its sliders, if it has any.

    A single point like `[1, 2]` is read as a one-row matrix. Vectors of such matrices,
    nested to any depth, are several lines of points, as `ISOMETRICS` gives: each
    innermost matrix is its own line, and a NaN row between lines keeps them apart.

    Evaluated `pointwise`, the matrix is evaluated once with its programs running. An
    element that doesn't come to a number leaves its point out.
    """
    from rederive.engine.vectors import Vector

    def gathered(value: Any) -> list[list[Any]]:
        if not isinstance(value, Vector) or not value.args:
            raise Unplottable("a data plot needs a matrix of two columns")
        if _point(value):
            return [[value]]
        if all(_point(row) for row in value.args):
            return [list(value.args)]
        return [line for part in value.args for line in gathered(part)]

    def arranged(value: Any) -> tuple[list[int], list[Any]]:
        lines = gathered(value)
        parts = [part for line in lines for point in line for part in point.args]
        # Where each line but the first begins, for the gap before it.
        return list(np.cumsum([len(line) for line in lines[:-1]], dtype=int)), parts

    def put(gaps: list[int], numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.insert(numbers.reshape(-1, 2), gaps, np.nan, axis=0)
        return _real_part(rows[:, 0]), _real_part(rows[:, 1])

    return _Given(node, context, sliders, pointwise, arranged, put)


#: The most parts of a figure that each have a color of their own.
COLORS = len(SOLID_PALETTE)


class Figure(NamedTuple):
    """The shapes given as numeric points in space, as grids of points.

    Each row of `grids` is one grid: its rows, its columns, and the number of the part
    of the picture it belongs to, which has a color of its own (see `_parts`). Its
    points, row by row, follow those of the grids before it in `points`, whose rows are
    x, y and z. A grid of one row is a line through its points, and one of one point is
    that point.
    """

    grids: np.ndarray
    points: np.ndarray


def figure(node: Node, context: Context, pointwise: bool = False) -> Figure:
    """The shapes of a numeric triple, or a vector of such (see `shapes`)."""
    return shapes(node, context, (), pointwise)()


def shapes(
    node: Node, context: Context, sliders: Sequence[str] = (), pointwise: bool = False
) -> Callable[..., Figure]:
    """The shapes of a numeric triple, or a vector of such, nested to any depth, as a
    function of the sliders they have, if any.

    The arrangement says what the shapes are, as Derive's help on 3D data points lists
    them. `[x, y, z]`, alone or as the one row of a matrix, is a point. A matrix of such
    rows is a line through its points. A vector of equally many of those matrices is a
    grid: each matrix is a row of it, and neighbors are joined by panels; where each
    matrix has one row, they are separate points. Any other vector is whatever its
    elements are, together.

    A point with a coordinate that isn't a real number is all NaN, which leaves it out.
    The expression is evaluated once, with its programs running if `pointwise`.
    """

    def arranged(value: Any) -> tuple[np.ndarray, list[Any]]:
        grids, parts = [], []
        for number, shape in _parts(_shaped(value)):
            grids.append((len(shape), len(shape[0]), number))
            parts += [part for row in shape for point in row for part in point.args]
        return np.array(grids, dtype=np.int64), parts

    def put(grids: np.ndarray, numbers: np.ndarray) -> Figure:
        points = _real_part(numbers.reshape(-1, 3))
        points[np.isnan(points).any(axis=1)] = np.nan
        return Figure(grids, points)

    return _Given(node, context, sliders, pointwise, arranged, put)


class _Grid(tuple):
    """One grid of points: its rows, each a tuple of points. With a single row it is a
    line or a point, and otherwise it has panels."""


def _shaped(value: Any) -> Any:
    """A nested vector of triples as nested lists of the grids in it (see `figure`)."""
    from rederive.engine.vectors import Vector

    def row(one: Any) -> tuple[Any, ...] | None:
        """The points of a matrix with one point per row, or None for anything else."""
        if isinstance(one, Vector) and one.args and all(map(_triple, one.args)):
            return tuple(one.args)
        return None

    if not isinstance(value, Vector) or not value.args:
        raise Unplottable("a 3D data plot needs points of three coordinates")
    if _triple(value):
        return _Grid([(value,)])
    line = row(value)
    if line is not None:
        return _Grid([line])
    rows = [row(one) for one in value.args]
    if all(one is not None and len(one) == len(rows[0] or ()) for one in rows):
        if len(rows) == 1 or len(rows[0] or ()) > 1:
            return _Grid(rows)
    return [_shaped(one) for one in value.args]


def _parts(shapes: Any) -> list[tuple[int, _Grid]]:
    """The grids of a figure in order, each with the number of its part.

    The parts are what should be told apart by color. Where there are few of them, they
    are the single grids with panels, and the lines of a vector that holds nothing else:
    each face of a cube, or each of three curves. Points beside each other are one part,
    and so are many lines, such as those of a wire frame. Where that is more parts than
    there are colors, they are the members of the outermost vector: the triangles of a
    polyhedron and its squares, where those are its two members.
    """

    def flat(one: Any) -> list[_Grid]:
        if isinstance(one, _Grid):
            return [one]
        return [grid for part in one for grid in flat(part)]

    def units(one: Any) -> list[Any]:
        if isinstance(one, _Grid):
            return [one]
        if len(one) == 1:
            return units(one[0])
        inside = flat(one)
        if any(len(grid) > 1 for grid in inside):
            return [each for part in one for each in units(part)]
        separate = all(len(grid[0]) == 1 for grid in inside)
        return [one] if separate or len(one) > COLORS else list(one)

    found = units(shapes)
    if len(found) > COLORS:
        while len(shapes) == 1:
            shapes = shapes[0]
        found = shapes
    return [(number, shape) for number, one in enumerate(found) for shape in flat(one)]


def _constant(
    node: Node,
    context: Context,
    pointwise: bool,
    sliders: Sequence[str] = (),
    values: Sequence[float] = (),
) -> Any:
    """The value of an expression with no variables but `sliders`; with its programs
    running and the sliders at `values` if `pointwise`."""
    if not pointwise:
        return _converted(node, context)
    try:
        return _batch([node], context, sliders).pointwise.value(*values)
    except Exception as error:
        raise Unplottable(_said(error)) from None


def _point(value: Any, size: int = 2) -> bool:
    """Whether a converted value is a point: a vector of `size` non-vectors."""
    from rederive.engine.vectors import Vector

    return (
        isinstance(value, Vector)
        and len(value.args) == size
        and not any(isinstance(part, Vector) for part in value.args)
    )


def _triple(value: Any) -> bool:
    """Whether a converted value is a point in space."""
    return _point(value, 3)


def number(node: Node | None, context: Context, default: float) -> float:
    """The value of a bound typed as an expression (like `-π`), or `default`.

    Evaluated here, on the sampling thread, rather than where it was typed.
    """
    if node is None:
        return default
    try:
        value = float(np.asarray(closure(node, context, ())()))
    except Exception:
        return default
    return value if np.isfinite(value) else default


def bound(node: Node | None, context: Context, default: Spelled) -> Spelled:
    """The value of a bound typed as an expression, as `number` gives it, and the text
    of the exact value it came to, for a range field to show (see `model.entered`); or
    `default`.

    The text is that of the engine's value, from which the number is computed, so it
    is never read off the number. A value with a variable in it has none.
    """
    if node is None:
        return default
    try:
        expression = _converted(node, context)
        value = float(np.asarray(_lambdified(expression, ())()))
    except Exception:
        return default
    if not np.isfinite(value):
        return default
    return value, _spelled(expression, context)


#: The constants a field writes as the worksheet draws them, by their written names.
GLYPHS = {"pi": "π", "#e": "ê"}


def _spelled(expression: Any, context: Context) -> str:
    """The exact value `expression` in the notation of a field, or "" if it has none.

    That is the text the app writes it as, with `π` and `ê` as the worksheet draws
    them, `√2` for the root of a number or a name, and a number's product with any of
    those juxtaposed, so twice π is `2π` and the root of 8 is `2√2`. The text is
    checked to read back as the written one does, and is that one if not.
    """
    import sympy as sp

    from rederive.engine.from_sympy import written_tree
    from rederive.syntax import ParseState, parse_expression
    from rederive.syntax.writer import write_expression, written

    if not isinstance(expression, sp.Expr) or expression.free_symbols:
        return ""
    try:
        text, tree = written(written_tree(expression, context))
    except Exception:
        return ""
    edits: dict[int, tuple[int, str]] = {}
    glyphs: set[int] = set()

    def walk(node: Node) -> None:
        children = node.children
        if node.kind is Kind.NAME and text[node.start : node.end] in GLYPHS:
            edits[node.start] = (node.end, GLYPHS[text[node.start : node.end]])
            glyphs.add(node.start)
        elif _root_of_atom(node, text):
            argument = children[1]
            edits[node.start] = (argument.start, "√")
            edits[argument.end] = (node.end, "")
            glyphs.add(node.start)
        for child in children:
            walk(child)
        if node.kind is Kind.PRODUCT:
            for left, right in zip(children, children[1:]):
                joined = text[left.end : right.start] == "*"
                if left.kind is Kind.NUMBER and joined and right.start in glyphs:
                    edits[left.end] = (right.start, "")

    walk(tree)
    parts, at = [], 0
    for start in sorted(edits):
        end, replacement = edits[start]
        parts += [text[at:start], replacement]
        at = end
    shown = "".join([*parts, text[at:]])
    try:
        same = write_expression(parse_expression(shown, ParseState()).node) == text
    except Exception:
        same = False
    return shown if same else text


def _root_of_atom(node: Node, text: str) -> bool:
    """Whether `node` is written as `SQRT(u)` with `u` a number or a name."""
    if node.kind is not Kind.CALL or len(node.children) != 2:
        return False
    head, argument = node.children
    return (
        head.kind is Kind.NAME
        and head.value == "SQRT"
        and argument.kind in (Kind.NUMBER, Kind.NAME)
        and text[node.start : node.end] == f"SQRT({text[argument.start:argument.end]})"
    )


def _converted(node: Node, context: Context) -> object:
    """`node` as a sympy object, as evaluated by the engine.

    The engine's `evaluated` resolves labels, assigned variables and defined functions
    first.
    """
    from rederive.engine.evaluate import evaluated

    try:
        return evaluated(node, context)
    except Exception as error:
        raise Unplottable(_said(error)) from None


def _lambdified(
    expression: object, variables: Sequence[str], real: bool = False
) -> Callable[..., np.ndarray]:
    """`expression` as a numeric function of `variables`, in that order."""
    import sympy as sp

    from rederive.engine.vectorized import lambdified

    named = {
        symbol.name: symbol
        for symbol in getattr(expression, "free_symbols", set())
        if isinstance(symbol, sp.Symbol)
    }
    symbols = [named.get(name, sp.Symbol(name)) for name in variables]
    try:
        function = lambdified(symbols, expression)
    except Exception as error:
        # A head the printer has no code for is evaluated point by point, provided
        # mpmath can print it.
        try:
            sp.lambdify(symbols, expression, modules="mpmath")
        except Exception:
            raise Unplottable(_said(error)) from None
        function = _unvectorized
    return _Numeric(function, expression, symbols, real=real)


def _unvectorized(*_arguments: Any) -> Any:
    """The fast path of an expression with none, which sends every point to the next."""
    raise TypeError("no vectorized evaluation")


def _said(error: Exception) -> str:
    """A one-line description of an exception, for the message line."""
    text = str(error).strip().splitlines()
    return text[0] if text else type(error).__name__


def _exact(expression: Any, symbols: Sequence[Any]) -> list[Callable[..., Any]]:
    """The fallback evaluators, in the order to try them.

    Lambdify's scipy and numpy namespaces cover less than the engine does. A head they
    lack is printed as a bare name, which resolves to nothing or to whatever Python has
    under it, and some are refused (see `engine.vectorized`). These fallbacks make
    anything the engine can approximate plottable, with the same values.

    Mpmath comes first: it is the arithmetic evalf uses, without the dispatch overhead,
    and 3 to 70 times faster per point. Sympy's evalf is second, for expressions mpmath
    can't handle; it is slower but always agrees with the engine.
    """
    import sympy as sp

    candidates: list[Callable[..., Any]] = []
    try:
        candidates.append(sp.lambdify(symbols, expression, modules="mpmath"))
    except Exception:
        pass
    candidates.append(_Evalf(expression, symbols))
    return candidates


class _Evalf:
    """Evaluates `expression` at one point with sympy, as the engine does."""

    def __init__(self, expression: Any, symbols: Sequence[Any]) -> None:
        self._expression = expression
        self._symbols = list(symbols)

    def __call__(self, *arguments: Any) -> complex:
        values = [_as_number(argument) for argument in arguments]
        bound = dict(zip(self._symbols, values, strict=True))
        return complex(self._expression.subs(bound).evalf())


def _as_number(value: Any) -> Any:
    """A numpy scalar as a sympy number.

    Real inputs stay real rather than becoming complex with a zero imaginary part,
    since sympy treats them differently: the factorial of 2.5 is a number, while that
    of `2.5 + 0i` is a branch.
    """
    import sympy as sp

    number = complex(value)
    if number.imag:
        return sp.Float(number.real) + sp.Float(number.imag) * sp.I
    return sp.Float(number.real)


def _probes(shape: tuple[int, ...]) -> list[int]:
    """Flat indices at which to probe the exact evaluators, spread across the sample.

    The probes lie along the sample's diagonal, one in the middle of each of
    `PROBE_POINTS` equal stretches, so each has its own value of every variable and
    none is on the sample's edge, where a range's bound may be a pole. Evenly spaced
    flat indices would not do: over a grid they fall on a few rows, sharing the value
    of the variable along the row, which may be a pole for all of them, as `y!` is at
    `y = -5`.
    """
    size = int(np.prod(shape)) if shape else 1
    if size <= PROBE_POINTS:
        return list(range(size))
    places = {
        tuple(int((index + 0.5) * length / PROBE_POINTS) for length in shape)
        for index in range(PROBE_POINTS)
    }
    return sorted(int(np.ravel_multi_index(place, shape)) for place in places)


class _Numeric:
    """A lambdified expression evaluated in the complex plane and masked to the reals.

    This implements the evaluation rules of design section 8: complex inputs so
    radicals have a real part, masking to the reals, non-finite values to NaN, numpy
    warnings silenced (plotting `1/x` divides by zero by design), and retries for
    functions sympy lambdifies imperfectly.

    Some numpy functions (`arctan2`, `floor`, `ceiling`, `Mod`) reject complex dtypes
    outright, so `ATAN(-y, x)` would plot nothing. The real parts of the inputs are
    therefore tried next. Nothing is lost, since inputs with a significant imaginary
    part are off the graph anyway.

    Last come the exact evaluators, which make anything the engine can approximate
    plottable. They are only used at points where the lambdified function failed, and
    gated by a probe, so a few points decide whether any exact evaluator works; if
    none does, those samples are NaN.
    """

    def __init__(
        self,
        function: Callable[..., object],
        expression: Any,
        symbols: Sequence[Any],
        real: bool = False,
    ) -> None:
        self._function = function
        self._expression = expression
        self._symbols = list(symbols)
        self._arity = len(self._symbols)
        #: Whether inputs are real. Only relations need that, since sympy raises on
        #: `x > 0` for complex x.
        self._dtype = np.float64 if real else np.complex128
        #: The exact evaluators, built at most once and kept for the life of the curve
        #: so zooming doesn't lambdify again.
        self._candidates: list[Callable[..., Any]] | None = None

    def __call__(self, *arguments: np.ndarray) -> np.ndarray:
        inputs = [np.asarray(argument, dtype=self._dtype) for argument in arguments]
        shape = np.broadcast(*inputs).shape if inputs else ()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                values = self._values(inputs, shape)
                if values.shape != shape:
                    # A constant expression lambdifies to a function returning a
                    # scalar.
                    values = np.broadcast_to(values, shape).copy()
                return _real_part(values)

    def _values(self, inputs: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
        """Evaluate over `inputs` by whatever means works.

        Tries the vectorized call on each variant of the inputs, then falls back to
        point-by-point evaluation.
        """
        for attempt in self._attempts(inputs):
            try:
                return np.asarray(self._function(*attempt), dtype=np.complex128)
            except Exception:
                continue
        return self._pointwise(inputs, shape)

    def _attempts(self, inputs: list[np.ndarray]) -> Iterator[list[np.ndarray]]:
        """The inputs as given, then their real parts (unless already real)."""
        yield inputs
        if self._dtype is not np.float64 and inputs:
            yield [_real_part(value) for value in inputs]

    def _pointwise(
        self, inputs: list[np.ndarray], shape: tuple[int, ...]
    ) -> np.ndarray:
        """Evaluate point by point, when the vectorized call failed.

        Each point tries the lambdified function first, then the exact evaluator. The
        probe runs at the first failing point rather than up front, so a function that
        only fails at a pole doesn't build an evaluator needlessly.
        """
        spreads = [
            [np.broadcast_to(value, shape).ravel() for value in attempt]
            for attempt in self._attempts(inputs)
        ]
        answers = np.full(int(np.prod(shape)) if shape else 1, np.nan, np.complex128)
        exact: Callable[..., Any] | None = None
        probed = False
        for index in range(answers.size):
            _check_cancelled()
            value = _at(self._function, spreads, index)
            if value is None:
                if not probed:
                    exact, probed = self._probed(spreads, shape), True
                if exact is not None:
                    value = _at(exact, spreads, index)
            answers[index] = np.nan if value is None else value
        return answers.reshape(shape)

    def _probed(
        self, spreads: list[list[np.ndarray]], shape: tuple[int, ...]
    ) -> Callable[..., Any] | None:
        """The first exact evaluator that works on this sample, or None.

        Probed anew for each sampling, since the answer depends on the points in view:
        a head undefined over one window may be defined over the next. The evaluators
        themselves, which are expensive to build, are cached.
        """
        if self._candidates is None:
            self._candidates = _exact(self._expression, self._symbols)
        for candidate in self._candidates:
            for place in _probes(shape):
                _check_cancelled()
                if _at(candidate, spreads, place) is not None:
                    return candidate
        return None


def _at(
    function: Callable[..., Any], spreads: list[list[np.ndarray]], index: int
) -> complex | None:
    """The value of `function` at one point, or None if it fails.

    None differs from NaN: NaN is a valid result (a point off the graph), while None
    means the evaluator failed and the next one should be tried.
    """
    for spread in spreads:
        try:
            return complex(function(*(value[index] for value in spread)))
        except Exception:
            continue
    return None


def budgeted(f: Callable[..., Any]) -> Callable[..., Any]:
    """`f`, its time limit started anew if it is evaluated point by point (see
    `POINTWISE_SECONDS`), as each sampling job does before it samples."""
    if isinstance(f, Slid):
        budgeted(f.closure)
    if isinstance(f, _Pointwise):
        f.batch.started = None
    if isinstance(f, Located):
        for closure in f.closures:
            budgeted(closure)
    return f


def _batch(
    parts: Sequence[Node], context: Context, variables: Sequence[str]
) -> _Batch:
    from rederive.engine.plot_form import Pointwise

    return _Batch(Pointwise(parts, context, variables))


class Cancelled(Exception):
    """A sampling evaluated point by point was stopped because it is no longer wanted:
    the view moved on, or the window closed. Its result would be dropped anyway."""


def _check_cancelled() -> None:
    if cancelled():
        raise Cancelled("no longer wanted")


class _Batch:
    """The engine's point evaluator (`engine.plot_form.Pointwise`) over arrays.

    Several closures may share one: the two of a parametric pair are evaluated together
    at each point, so a pair of arrays costs one evaluation per point, and each `RANDOM`
    draws once for both coordinates. The last batch is kept for that.

    Before each point, the sampling is stopped if it is no longer wanted
    or has run past its time (see `budgeted`). A call for a single point, as tracing
    makes, is never stopped.
    """

    def __init__(self, pointwise: Any) -> None:
        self.pointwise = pointwise
        #: When the current sampling began, or None until its first point.
        self.started: float | None = None
        self._last: tuple[Any, list[np.ndarray]] | None = None

    def __call__(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        """The parts' values at the points `inputs` give, one complex array per part,
        NaN where a part has no number."""
        shape = np.broadcast(*inputs).shape if inputs else ()
        spreads = [np.broadcast_to(value, shape).ravel() for value in inputs]
        key = (shape, tuple(spread.tobytes() for spread in spreads))
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        size = int(np.prod(shape)) if shape else 1
        count = len(self.pointwise.parts)
        answers = np.full((count, size), np.nan, dtype=np.complex128)
        watched = size > 1
        if watched and self.started is None:
            self.started = time.monotonic()
        for index in range(size):
            if watched:
                _check_cancelled()
                assert self.started is not None
                if time.monotonic() - self.started > POINTWISE_SECONDS:
                    raise Unplottable(TOO_SLOW.format(seconds=POINTWISE_SECONDS))
            found = self.pointwise.at(*(float(spread[index]) for spread in spreads))
            if (
                watched
                and self.pointwise.points == ENDLESS_POINTS
                and self.pointwise.overrun == ENDLESS_POINTS
            ):
                from rederive.engine.plot_form import POINT_STEPS

                raise Unplottable(ENDLESS.format(steps=POINT_STEPS))
            for part, value in enumerate(found):
                if value is not None:
                    answers[part, index] = value
        values = [answers[part].reshape(shape) for part in range(count)]
        self._last = (key, values)
        return values


class _Pointwise:
    """A closure whose expression is evaluated anew at each point by the engine.

    `combined` makes one complex array of the parts' values (the first by default);
    like any closure, the result is real where the value is real, and NaN elsewhere.
    """

    def __init__(
        self,
        batch: _Batch,
        combined: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    ) -> None:
        self.batch = batch
        self._combined = combined or (lambda values: values[0])

    def __call__(self, *arguments: np.ndarray) -> np.ndarray:
        inputs = [
            np.real(np.asarray(argument)).astype(np.float64) for argument in arguments
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                values = np.asarray(self._combined(self.batch(inputs)), np.complex128)
                return _real_part(values)


def _real_part(values: np.ndarray) -> np.ndarray:
    """The real values of `values`, with everything else NaN.

    A value is real if its imaginary part is negligible relative to its magnitude,
    since rounding residue grows with the value.
    """
    real = values.real
    imaginary = np.abs(values.imag)
    keep = np.isfinite(real) & np.isfinite(imaginary)
    keep &= imaginary <= REAL_TOLERANCE * (1.0 + np.abs(real))
    return np.where(keep, real, np.nan).astype(np.float64, copy=False)


def sample_adaptive(
    f: Callable[..., np.ndarray],
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size_px: tuple[float, float],
    report: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `f` over `xrange` to subpixel accuracy on a canvas of the given size.

    Both ranges and the pixel size are needed because the tolerance is in screen space.

    `report` is called with the uniform pass right away, so a slow curve appears in
    outline during refinement. The arrays it receives are not the ones returned.

    Returns x and y, with NaN where the curve has no real value and at jumps, so that
    a plot item with `connect="finite"` leaves gaps there. There is no accuracy
    setting: the result is always subpixel, and zooming reveals more detail.
    """
    a, b = float(xrange[0]), float(xrange[1])
    width, height = float(size_px[0]), float(size_px[1])
    span = float(yrange[1]) - float(yrange[0])
    if not np.isfinite(a) or not np.isfinite(b) or b <= a or width <= 0:
        return np.empty(0), np.empty(0)
    # Pixels per unit on each axis, which is all of the view transform the tolerance
    # needs. With zero view height, deviation can't be measured, so only the uniform
    # pass is used.
    across = width / (b - a)
    up = height / span if span > 0 and height > 0 else 0.0
    xs = np.linspace(a, b, INITIAL_POINTS)
    ys = f(xs)
    if report is not None:
        report(xs, ys)
    xs, ys, standing = _refine(f, xs, ys, across, up)
    return _cut(xs, ys, standing, abs(span), up)


def _refine(
    f: Callable[..., np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    across: float,
    up: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bisect until every interval is within tolerance or can't be refined further.

    `flags` marks the intervals still needing a midpoint. An interval whose midpoint is
    within tolerance is settled; otherwise both halves inherit the flag. Intervals
    still flagged at the end (depth exhausted or narrower than a pixel) are where
    refinement gave up.

    Giving up doesn't by itself mean a discontinuity, which is what `held` is for. Both
    steep slopes and jumps have midpoints far from their chords, but bisection treats
    them differently: a jump stays entirely in one half, while a slope splits its height
    between the halves. So each half records whether it kept its parent's height, and
    an interval that kept it at every level is a jump. That set is returned, so
    `TAN(x)` keeps its poles, while `x·SIN(x)` zoomed out until it oscillates faster
    than the pixels is drawn as a solid band rather than full of gaps.
    """
    flags = np.ones(max(len(xs) - 1, 0), dtype=bool)
    held = flags.copy()
    for _ in range(MAX_DEPTH):
        if len(xs) > MAX_POINTS:
            break
        wide = np.diff(xs) * across > NARROWEST_PX
        splitting = np.nonzero(flags & wide)[0]
        if not splitting.size:
            break
        middles = (xs[splitting] + xs[splitting + 1]) / 2.0
        values = f(middles)
        chords = (ys[splitting] + ys[splitting + 1]) / 2.0
        children = _strayed(ys[splitting], ys[splitting + 1], values, chords, up)
        heights, kept = np.abs(ys[splitting + 1] - ys[splitting]), held[splitting]
        right = np.abs(ys[splitting + 1] - values)
        left = np.abs(values - ys[splitting])
        # `insert` places its value before the given index, so the inserted value is
        # the left half and the existing one becomes the right half.
        held[splitting] = kept & (right > HELD_FRACTION * heights)
        held = np.insert(held, splitting, kept & (left > HELD_FRACTION * heights))
        flags[splitting] = children
        flags = np.insert(flags, splitting, children)
        xs = np.insert(xs, splitting + 1, middles)
        ys = np.insert(ys, splitting + 1, values)
    return xs, ys, flags & held


def _strayed(
    left: np.ndarray,
    right: np.ndarray,
    middle: np.ndarray,
    chord: np.ndarray,
    up: float,
) -> np.ndarray:
    """Which of these midpoints call for another bisection.

    There are two reasons. A midpoint more than `TOLERANCE_PX` off its chord means the
    curve bends there. An interval with one real and one non-real endpoint straddles
    the edge of the domain (`SQRT(x)` at 0, or a pole), and is bisected to subpixel
    width regardless, so the curve starts in the right place.

    An interval with nothing real at either end or in the middle is outside the domain,
    with nothing to resolve.
    """
    here = np.isfinite(middle)
    edges = np.isfinite(left) & np.isfinite(right)
    straddling = (np.isfinite(left) != np.isfinite(right)) | (edges != here)
    strayed = np.zeros(middle.shape, dtype=bool)
    settled = edges & here
    deviation = np.abs(np.where(settled, middle - chord, 0.0)) * up
    strayed[settled] = deviation[settled] > TOLERANCE_PX
    strayed |= straddling
    return strayed


def _cut(
    xs: np.ndarray,
    ys: np.ndarray,
    standing: np.ndarray,
    span: float,
    up: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Insert a NaN at every jump, so no stroke is drawn across it.

    A jump is an interval bisection couldn't resolve (see `_refine`) across which the
    value changes by more than the visible height (a pole) or by more than `JUMP_PX`
    (a step). Either way the curve has no points in between.

    `TAN(x)` and `SIGN(x)` are the test cases for the two conditions.
    """
    if len(xs) < 2:
        return xs, ys
    steps = np.abs(np.diff(ys))
    joined = np.isfinite(ys[:-1]) & np.isfinite(ys[1:])
    jumping = (steps > span) if span > 0 else np.zeros(steps.shape, dtype=bool)
    jumping |= steps * up > JUMP_PX
    cutting = np.nonzero(standing & joined & jumping)[0]
    if not cutting.size:
        return xs, ys
    middles = (xs[cutting] + xs[cutting + 1]) / 2.0
    return (
        np.insert(xs, cutting + 1, middles),
        np.insert(ys, cutting + 1, np.nan),
    )


@dataclass(frozen=True)
class Sampled:
    """A sampled parametric curve, for drawing and tracing.

    The parameter values are kept because tracing uses them: the marker sits at a t,
    steps by a fraction of the t range, and snaps to the nearest sample.

    `gave_up` is the parameter value where refinement gave up at a jump, such as a
    pole, which the window reports; otherwise None.
    """

    ts: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    gave_up: float | None = None


def sample_curve(
    fx: Callable[..., np.ndarray],
    fy: Callable[..., np.ndarray],
    trange: tuple[float, float],
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size_px: tuple[float, float],
    report: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> Sampled:
    """Sample the curve `(fx(t), fy(t))` over `trange` to subpixel accuracy.

    Like `sample_adaptive`, but with error measured as a distance in the plane, since a
    parametric curve can double back, stop, or leave the view and return. An interval
    is settled when its midpoint is within `TOLERANCE_PX` of the chord and its ends are
    close on the screen; one that is neither after `MAX_DEPTH` bisections is a jump and
    gets a NaN.

    So `[t, 1/t]` ends with a gap: its branches never come close on the screen, so
    refinement stops at the depth cap and `gave_up` records the t.
    """
    a, b = float(trange[0]), float(trange[1])
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        return Sampled(np.empty(0), np.empty(0), np.empty(0))
    across, up = _pixels_per_unit(xrange, yrange, size_px)
    ts = np.linspace(a, b, INITIAL_POINTS)
    xs, ys = fx(ts), fy(ts)
    if report is not None:
        report(xs, ys)
    ts, xs, ys, standing = _refine_curve(fx, fy, ts, xs, ys, across, up)
    return _cut_curve(ts, xs, ys, standing, across, up)


def _pixels_per_unit(
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size_px: tuple[float, float],
) -> tuple[float, float]:
    """Pixels per unit on each axis.

    A degenerate view (zero width, height or canvas size) gives zero, so nothing
    exceeds the tolerance and only the uniform pass is used.
    """
    width, height = float(size_px[0]), float(size_px[1])
    span_x = float(xrange[1]) - float(xrange[0])
    span_y = float(yrange[1]) - float(yrange[0])
    across = width / span_x if span_x > 0 and width > 0 else 0.0
    up = height / span_y if span_y > 0 and height > 0 else 0.0
    return across, up


def _refine_curve(
    fx: Callable[..., np.ndarray],
    fy: Callable[..., np.ndarray],
    ts: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    across: float,
    up: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bisect in t until every interval is straight on the screen.

    The jump detection works as in `_refine`, using screen distance instead of height:
    only intervals whose ends stayed as far apart as their parent's at every level are
    jumps, so a curve that merely moves faster than the pixels is still drawn.
    """
    flags = np.ones(max(len(ts) - 1, 0), dtype=bool)
    held = flags.copy()
    for _ in range(MAX_DEPTH):
        if len(ts) > MAX_POINTS:
            break
        reach = _apart(xs[:-1], ys[:-1], xs[1:], ys[1:], across, up)
        splitting = np.nonzero(flags & (reach > NARROWEST_PX))[0]
        if not splitting.size:
            break
        middles = (ts[splitting] + ts[splitting + 1]) / 2.0
        mx, my = fx(middles), fy(middles)
        chord_x = (xs[splitting] + xs[splitting + 1]) / 2.0
        chord_y = (ys[splitting] + ys[splitting + 1]) / 2.0
        strayed = _apart(mx, my, chord_x, chord_y, across, up) > TOLERANCE_PX
        # Intervals straddling the domain edge are bisected regardless of distance;
        # those with nothing real in them are outside the domain and left alone.
        here = np.isfinite(mx) & np.isfinite(my)
        left = np.isfinite(xs[splitting]) & np.isfinite(ys[splitting])
        right = np.isfinite(xs[splitting + 1]) & np.isfinite(ys[splitting + 1])
        edges = left & right
        straddling = (left != right) | (edges != here)
        children = np.where(edges & here, strayed, straddling)
        reaches, kept = reach[splitting], held[splitting]
        second = _apart(mx, my, xs[splitting + 1], ys[splitting + 1], across, up)
        first = _apart(xs[splitting], ys[splitting], mx, my, across, up)
        # `insert` places its value before the given index, so the inserted value is
        # the first half and the existing one becomes the second.
        held[splitting] = kept & (second > HELD_FRACTION * reaches)
        held = np.insert(held, splitting, kept & (first > HELD_FRACTION * reaches))
        flags[splitting] = children
        flags = np.insert(flags, splitting, children)
        ts = np.insert(ts, splitting + 1, middles)
        xs = np.insert(xs, splitting + 1, mx)
        ys = np.insert(ys, splitting + 1, my)
    return ts, xs, ys, flags & held


def _apart(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    across: float,
    up: float,
) -> np.ndarray:
    """The screen distance between two points, in pixels.

    A NaN point is infinitely far from anything, so domain edges keep being refined
    rather than being settled by NaN failing every comparison.
    """
    dx = (np.asarray(x2) - np.asarray(x1)) * across
    dy = (np.asarray(y2) - np.asarray(y1)) * up
    away = np.hypot(dx, dy)
    return np.where(np.isnan(away), np.inf, away)


def _cut_curve(
    ts: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    standing: np.ndarray,
    across: float,
    up: float,
) -> Sampled:
    """Insert a NaN at every jump refinement couldn't close.

    Two samples a subpixel step of t apart but far apart on the screen, which bisection
    didn't bring closer (as `standing` says), belong to separate branches.
    """
    if len(ts) < 2:
        return Sampled(ts, xs, ys)
    away = _apart(xs[:-1], ys[:-1], xs[1:], ys[1:], across, up)
    ends = np.isfinite(xs) & np.isfinite(ys)
    joined = ends[:-1] & ends[1:]
    cutting = np.nonzero(standing & joined & (away > JUMP_PX))[0]
    gave_up = float(ts[cutting[0]]) if cutting.size else None
    if not cutting.size:
        return Sampled(ts, xs, ys, gave_up)
    middles = (ts[cutting] + ts[cutting + 1]) / 2.0
    return Sampled(
        np.insert(ts, cutting + 1, middles),
        np.insert(xs, cutting + 1, np.nan),
        np.insert(ys, cutting + 1, np.nan),
        gave_up,
    )


#: How finely a space curve is sampled, as a fraction of its size. The curve has no
#: pixels until the box is known, so its largest extent stands for the width of a
#: canvas this many pixels wide, and the tolerances of the plane apply to that.
SPACE_PIXELS = 800.0

#: Points in a space curve's initial uniform pass. More than a plane curve's, since a
#: curve that winds many times, like a torus knot, needs several points per winding
#: before refinement can tell where it bends.
SPACE_POINTS = 513


def sample_space(
    f: Callable[..., np.ndarray], trange: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the space curve `f(t)`, a `Located`, over `trange`.

    Like `sample_curve`, but in space and measured against the curve's size (see
    `SPACE_PIXELS`): an interval is bisected while its midpoint is off the chord or its
    ends are apart, and one that stays apart at the depth cap is a jump and gets a gap.
    Returns the parameter values and the points, an array of shape (n, 3), with NaN
    rows where the curve has no real point and at jumps.
    """
    a, b = float(trange[0]), float(trange[1])
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        return np.empty(0), np.empty((0, 3))
    ts = np.linspace(a, b, SPACE_POINTS)
    points = np.asarray(f(ts), dtype=np.float64)
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) < 2:
        return ts, points
    size = float(np.max(finite.max(axis=0) - finite.min(axis=0)))
    scale = SPACE_PIXELS / size if size > 0 else 0.0
    flags = np.ones(len(ts) - 1, dtype=bool)
    held = flags.copy()
    for _ in range(MAX_DEPTH):
        if len(ts) > MAX_POINTS:
            break
        reach = _distance(points[:-1], points[1:], scale)
        splitting = np.nonzero(flags & (reach > NARROWEST_PX))[0]
        if not splitting.size:
            break
        middles = (ts[splitting] + ts[splitting + 1]) / 2.0
        found = np.asarray(f(middles), dtype=np.float64)
        chords = (points[splitting] + points[splitting + 1]) / 2.0
        strayed = _distance(found, chords, scale) > TOLERANCE_PX
        here = np.isfinite(found).all(axis=1)
        left = np.isfinite(points[splitting]).all(axis=1)
        right = np.isfinite(points[splitting + 1]).all(axis=1)
        edges = left & right
        straddling = (left != right) | (edges != here)
        children = np.where(edges & here, strayed, straddling)
        reaches, kept = reach[splitting], held[splitting]
        second = _distance(found, points[splitting + 1], scale)
        first = _distance(points[splitting], found, scale)
        held[splitting] = kept & (second > HELD_FRACTION * reaches)
        held = np.insert(held, splitting, kept & (first > HELD_FRACTION * reaches))
        flags[splitting] = children
        flags = np.insert(flags, splitting, children)
        ts = np.insert(ts, splitting + 1, middles)
        points = np.insert(points, splitting + 1, found, axis=0)
    away = _distance(points[:-1], points[1:], scale)
    ends = np.isfinite(points).all(axis=1)
    cutting = np.nonzero(flags & held & ends[:-1] & ends[1:] & (away > JUMP_PX))[0]
    if cutting.size:
        middles = (ts[cutting] + ts[cutting + 1]) / 2.0
        ts = np.insert(ts, cutting + 1, middles)
        points = np.insert(points, cutting + 1, np.nan, axis=0)
    return ts, points


def _distance(one: np.ndarray, other: np.ndarray, scale: float) -> np.ndarray:
    """The distances between two arrays of points, scaled; NaN points are infinitely
    far apart, as in `_apart`."""
    away = np.linalg.norm(np.asarray(other) - np.asarray(one), axis=-1) * scale
    return np.where(np.isnan(away), np.inf, away)


def grid_eval(
    f: Callable[..., np.ndarray],
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    nx: int,
    ny: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `f` over a rectangle, for plots that are areas rather than lines.

    Returns the two axis vectors and the `nx` by `ny` value array indexed `[i, j]` for
    x[i], y[j], as `contour`, `ImageItem` and the surface mesh expect. Non-real and
    non-finite values are NaN, leaving holes in contours and meshes. For a `Located`,
    x and y are the parameters and each value is a point, with a last axis of three.
    """
    xs, ys, grid_x, grid_y = _mesh(xrange, yrange, nx, ny)
    return xs, ys, f(grid_x, grid_y)


def _mesh(
    xrange: tuple[float, float], yrange: tuple[float, float], nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The axis vectors of an `nx` by `ny` grid over a rectangle, and the x and y of
    its points, indexed `[i, j]`."""
    xs = np.linspace(float(xrange[0]), float(xrange[1]), max(int(nx), 2))
    ys = np.linspace(float(yrange[0]), float(yrange[1]), max(int(ny), 2))
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    return xs, ys, grid_x, grid_y


#: The most points of a volume evaluated in one call: a slab of the grid at a time, so
#: that the complex intermediate arrays of a large grid don't all exist at once.
SLAB_POINTS = 1 << 18


def volume_eval(
    f: Callable[..., np.ndarray],
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    zrange: tuple[float, float],
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `f` over a box, for an implicit surface: the counterpart of `grid_eval`
    over three axes, with `count` samples on each.

    Returns the three axis vectors and the value array indexed `[i, j, k]` for x[i],
    y[j], z[k]; non-real and non-finite values are NaN. The box is evaluated a slab of
    x at a time (see `SLAB_POINTS`).
    """
    count = max(int(count), 2)
    xs, ys, zs = (
        np.linspace(float(span[0]), float(span[1]), count)
        for span in (xrange, yrange, zrange)
    )
    values = np.empty((count, count, count), dtype=np.float64)
    step = max(SLAB_POINTS // (count * count), 1)
    for start in range(0, count, step):
        grid_x, grid_y, grid_z = np.meshgrid(
            xs[start : start + step], ys, zs, indexing="ij"
        )
        values[start : start + step] = f(grid_x, grid_y, grid_z)
    return xs, ys, zs, values


#: How many times to halve a cell edge to find where the surface stops being real. Six
#: halvings put the crossing within 1/64 of a cell, well under a pixel.
BOUNDARY_BISECTIONS = 6


@dataclass(frozen=True)
class Boundary:
    """Where a surface stops being real, refined along its grid's cell edges.

    `across` holds the x of the crossing on each edge along x (indexed `[i, j]` for the
    edge from x[i] to x[i+1] at y[j]), and `along` the y of the crossing on each edge
    along y (indexed `[i, j]` for the edge from y[j] to y[j+1] at x[i]). The `_z` arrays
    hold the surface's value there, on the defined side. Edges that don't straddle the
    boundary hold NaN. The mesh and wireframe place their boundary vertices on these.

    For a parametric surface, x and y are its two parameters and the value is its
    point, so the `_z` arrays have a last axis of three.
    """

    across: np.ndarray
    across_z: np.ndarray
    along: np.ndarray
    along_z: np.ndarray


def grid_boundary(
    f: Callable[..., np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
) -> Boundary:
    """Where `f` stops being real along the grid's edges, to a fraction of a cell.

    For each cell edge with one defined and one undefined end, the crossing is
    bisected on the closure. The defined end moves to each midpoint with a real
    value, ending within 1/64 of a cell of the boundary. It depends only on the domain
    and grid, not the box, so it runs on the sampling thread with `grid_eval` and is
    cached with its arrays.
    """
    zs = np.asarray(values, dtype=np.float64)
    if zs.ndim not in (2, 3):
        empty = np.empty((0, 0))
        return Boundary(empty, empty, empty, empty)
    # A parametric surface's values are points; a point is defined if all of it is.
    defined = np.isfinite(zs) if zs.ndim == 2 else np.isfinite(zs).all(axis=-1)
    nx, ny = defined.shape
    point = zs.shape[2:]
    across = np.full((max(nx - 1, 0), ny), np.nan)
    across_z = np.full((max(nx - 1, 0), ny, *point), np.nan)
    along = np.full((nx, max(ny - 1, 0)), np.nan)
    along_z = np.full((nx, max(ny - 1, 0), *point), np.nan)

    def lifted(flags: np.ndarray) -> np.ndarray:
        return flags.reshape(flags.shape + (1,) * len(point))

    ii, jj = np.nonzero(defined[:-1, :] != defined[1:, :])
    if ii.size:
        first = defined[ii, jj]
        starts = np.where(lifted(first), zs[ii, jj], zs[ii + 1, jj])
        found, worth = _bisected(
            lambda middle: f(middle, ys[jj]),
            np.where(first, xs[ii], xs[ii + 1]),
            np.where(first, xs[ii + 1], xs[ii]),
            starts,
        )
        across[ii, jj], across_z[ii, jj] = found, worth
    ii, jj = np.nonzero(defined[:, :-1] != defined[:, 1:])
    if ii.size:
        first = defined[ii, jj]
        starts = np.where(lifted(first), zs[ii, jj], zs[ii, jj + 1])
        found, worth = _bisected(
            lambda middle: f(xs[ii], middle),
            np.where(first, ys[jj], ys[jj + 1]),
            np.where(first, ys[jj + 1], ys[jj]),
            starts,
        )
        along[ii, jj], along_z[ii, jj] = found, worth
    return Boundary(across, across_z, along, along_z)


def _bisected(
    f: Callable[[np.ndarray], np.ndarray],
    real: np.ndarray,
    lost: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bisect all edges between their real and non-real ends at once.

    Each halving is one vectorized call over all edges. Returns the final real ends and
    the surface's values there, which are always real, since an end only moves to a
    midpoint with a real value. The values may be points, with a last axis of three.
    """
    for _ in range(BOUNDARY_BISECTIONS):
        middle = (real + lost) / 2.0
        answered = np.asarray(f(middle), dtype=np.float64)
        finite = np.isfinite(answered)
        if answered.ndim > middle.ndim:
            settled = finite.all(axis=-1)
            values = np.where(settled[..., None], answered, values)
        else:
            settled = finite
            values = np.where(settled, answered, values)
        real, lost = np.where(settled, middle, real), np.where(settled, lost, middle)
    return real, values


#: Feature names, as shown on the status bar.
ROOT = "root"
MAXIMUM = "maximum"
MINIMUM = "minimum"
CROSSING = "intersection"

#: How close to zero a refined root must be, relative to the bracketing values. A
#: bracket that converges on a pole leaves the function huge, and is rejected.
ROOT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Feature:
    """A notable point of a curve, which trace mode snaps to.

    For an intersection, `other` is the index of the other curve, so the window can
    name it; it is -1 for other features.
    """

    x: float
    y: float
    kind: str
    other: int = -1


def features(
    xs: np.ndarray,
    ys: np.ndarray,
    f: Callable[..., np.ndarray],
    others: Sequence[Callable[..., np.ndarray]] = (),
) -> tuple[Feature, ...]:
    """The roots, extrema and intersections of a sampled curve, in x order.

    The samples show where to look (a sign change of y, of its differences, or of the
    difference with another curve), and the closure gives the exact location. Features
    read off the samples alone would move when the window was resized. All the places
    of one kind are refined together, by scipy's elementwise solvers, so each step is
    one call of the closure over all of them.

    A sign change across a gap is a pole, not a root, and is skipped: only intervals
    with both ends finite are considered, so the NaN the sampler put at the pole of
    `TAN(x)` keeps it from counting as a zero. A refinement that converges on a value
    not near zero is also dropped, as an unmarked pole.
    """
    if len(xs) < 3:
        return ()
    for closure in (f, *others):
        budgeted(closure)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    found = _zeros(xs, ys, _elementwise(f), ROOT)
    found += _extrema(xs, ys, _elementwise(f))
    for index, other in enumerate(others):
        try:
            values = ys - np.asarray(other(xs), dtype=np.float64)
        except Exception:
            continue
        crossings = _zeros(xs, values, _elementwise(_minus(f, other)), CROSSING)
        heights = _elementwise(f)(np.array([feature.x for feature in crossings]))
        found += [
            Feature(feature.x, float(height), CROSSING, index)
            for feature, height in zip(crossings, heights, strict=True)
        ]
    return tuple(sorted(found, key=lambda feature: feature.x))


def _minus(
    f: Callable[..., np.ndarray], g: Callable[..., np.ndarray]
) -> Callable[..., np.ndarray]:
    """The difference of two curves, whose roots are their intersections."""
    return lambda x: f(x) - g(x)


def _elementwise(f: Callable[..., np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """`f` as scipy's elementwise solvers call it: an array of floats in, an array of
    the same shape out, NaN where `f` fails rather than an exception."""

    def called(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        try:
            values = np.asarray(f(x), dtype=np.float64)
            return np.broadcast_to(values, x.shape).copy()
        except Exception:
            return np.full(x.shape, np.nan)

    return called


def _zeros(
    xs: np.ndarray,
    ys: np.ndarray,
    f: Callable[[np.ndarray], np.ndarray],
    kind: str,
) -> list[Feature]:
    """Where a sampled function changes sign, refined to the function's root.

    Each bracket is refined by Chandrupatla's method, which can't leave it, as a
    secant step on a steep curve could, and converges in about ten evaluations where
    bisection takes fifty.
    """
    from scipy.optimize.elementwise import find_root

    finite = np.isfinite(ys)
    found = [Feature(float(x), 0.0, kind) for x in xs[finite & (ys == 0.0)]]
    left, right = ys[:-1], ys[1:]
    (starts,) = np.nonzero(finite[:-1] & finite[1:] & (left * right < 0.0))
    if not starts.size:
        return found
    with np.errstate(all="ignore"):
        result = find_root(f, (xs[starts], xs[starts + 1]))
    scale = np.maximum(np.abs(left[starts]), np.abs(right[starts]))
    # A converged bracket around a pole nobody gapped leaves the value far from zero.
    kept = (result.status == 0) & np.isfinite(result.f_x)
    kept &= np.abs(result.f_x) <= ROOT_TOLERANCE * (1.0 + scale)
    return found + [Feature(float(x), 0.0, kind) for x in result.x[kept]]


def _extrema(
    xs: np.ndarray, ys: np.ndarray, f: Callable[[np.ndarray], np.ndarray]
) -> list[Feature]:
    """Where the sampled slope changes sign, refined to the turning point.

    The bracket is three consecutive samples with the middle one highest or lowest,
    the best first guess since adaptive sampling placed it. It is refined by
    Chandrupatla's minimization, which fits a parabola where the curve is smooth and
    falls back to golden-section steps where it isn't.
    """
    from scipy.optimize.elementwise import find_minimum

    left, middle, right = ys[:-2], ys[1:-1], ys[2:]
    usable = np.isfinite(left) & np.isfinite(middle) & np.isfinite(right)
    usable &= (xs[:-2] < xs[1:-1]) & (xs[1:-1] < xs[2:])
    found: list[Feature] = []
    for kind, sign, turning in (
        (MAXIMUM, -1.0, (middle > left) & (middle >= right)),
        (MINIMUM, 1.0, (middle < left) & (middle <= right)),
    ):
        (places,) = np.nonzero(usable & turning)
        if not places.size:
            continue
        with np.errstate(all="ignore"):
            result = find_minimum(
                lambda x, sign=sign: sign * f(x),
                (xs[places], xs[places + 1], xs[places + 2]),
            )
        # Short of convergence, as where the curve is flat to rounding, the best point
        # found is still an extremum to the closure's accuracy.
        kept = (result.status != -1) & np.isfinite(result.x) & np.isfinite(result.f_x)
        found += [
            Feature(float(x), float(sign * value), kind)
            for x, value in zip(result.x[kept], result.f_x[kept], strict=True)
        ]
    return found


def finite_fraction(values: Iterable[float] | np.ndarray) -> float:
    """The fraction of a sampled curve that is real and finite.

    Zero means an empty picture, which the window explains with a message.
    """
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return 0.0
    return float(np.count_nonzero(np.isfinite(array)) / array.size)
