"""Toolkit-independent arithmetic for framing plot views.

A new window shows x in [-5, 5] with equal scales, so circles are round, and the mouse
does the rest. A window reframes itself only when a newly added curve has finite values
but none in view, and then it says so. This module computes the default framing for a
canvas shape, the rectangle that fits a set of samples, whether anything is in view,
where axis lines go when the origin is off screen, polar coordinates, and the view
history. Windows decide what to do with the results (aspect lock, padding, drawing).

A 3D window is framed by its box, since the mouse only rotates it. This module has its
default floor, sampling grid, the box several plots share, the floor its surfaces are
sampled over, and the box doubled or halved. They are here so that both backends open on
the same picture.

Numpy is imported only inside the functions that take sample arrays, so the rest can be
used from the browser's main thread without loading numpy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "CLIP_FACTOR",
    "DEFAULT_DOMAIN",
    "DEFAULT_GRID",
    "DEFAULT_ZRANGE",
    "MAX_GRID",
    "MIN_GRID",
    "PERCENTILES",
    "UNREACHED",
    "Boxed",
    "History",
    "Reach",
    "Span",
    "axis_at",
    "boxed",
    "fitting",
    "floored",
    "framing",
    "home_range",
    "polar",
    "pooled",
    "scaled",
]

#: The default framing: x from -5 to 5, with y following from equal scales.
DEFAULT_HALF_WIDTH = 5.0

#: The domain of a new 3D window and its samples per axis. 64 is dense enough that
#: `SIN(x*y)` over the default domain doesn't alias; the cap stops a typed grid from
#: asking for a quarter of a million vertices, and two samples are the fewest that span
#: a range.
DEFAULT_DOMAIN = (-5.0, 5.0)
DEFAULT_GRID = 64
MIN_GRID = 2
MAX_GRID = 256

#: The z range of an empty 3D window.
DEFAULT_ZRANGE = (-1.0, 1.0)

#: When to clip the box's z range to the middle percentiles of the values. If the full
#: range is more than four times the middle 98%, there is a spike, and fitting it would
#: flatten everything else.
PERCENTILES = (1.0, 99.0)
CLIP_FACTOR = 4.0

#: A 2D range: (x bounds, y bounds).
Ranges = tuple[tuple[float, float], tuple[float, float]]

#: A 3D window's box: x, y and z bounds.
Spans = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class Span:
    """A surface's z range: the full range and the middle (percentile) range.

    Both are reported because whether to clip depends on all surfaces in the window;
    `pooled` decides. Passing four numbers rather than the values lets the browser's
    worker report them to the pane.
    """

    low: float
    high: float
    inner_low: float
    inner_high: float


def pooled(spans: Sequence[Span]) -> tuple[tuple[float, float], bool] | None:
    """The z range shared by all surfaces in a window, and whether it was clipped.

    Surfaces in one window share a vertical scale so they can be compared. The range is
    the union of the full ranges, or, if clipping, the union of the middle ranges.

    Returns None if no surface has a finite value. Uses no numpy, so the browser's main
    thread can call it.
    """
    if not spans:
        return None
    low = min(span.low for span in spans)
    high = max(span.high for span in spans)
    tight = (
        min(span.inner_low for span in spans),
        max(span.inner_high for span in spans),
    )
    clipped = False
    if tight[1] > tight[0] and (high - low) > CLIP_FACTOR * (tight[1] - tight[0]):
        low, high, clipped = tight[0], tight[1], True
    if high <= low:
        # A plane would give the box zero height, which can't be divided by.
        low, high = low - 1.0, high + 1.0
    return (low, high), clipped


#: Where an implicit surface was found to lie, an axis at a time: its span on the axis,
#: or None where it has none that could be found, as `surface.reach` searches for it.
Reach = tuple[Span | None, Span | None, Span | None]

#: The reach of an implicit surface that hasn't been searched for, or has none.
UNREACHED: Reach = (None, None, None)


class Boxed(NamedTuple):
    """A 3D window's box, as `boxed` chooses it.

    `clipped` says that an axis was clipped to the middle percentiles of its values, as
    `pooled` decides.
    """

    spans: Spans
    clipped: bool = False


def floored(
    xdomain: tuple[float, float],
    ydomain: tuple[float, float],
    shapes: Sequence[tuple[Span, Span, Span]],
    fixed: Spans | None = None,
    implicit: Sequence[Reach] = (),
) -> Ranges:
    """The floor the surfaces of a 3D window are sampled over: its x and y ranges.

    `xdomain` and `ydomain` are the floor as last typed, or the default one, and the
    other arguments are `boxed`'s. In a window of surfaces alone the floor is that, and
    the box stands on it. With a shape or an implicit surface in the window, the box is
    one scale on all three axes, and the surfaces span its floor: a typed box's, or
    that of the cube `boxed` fits to the shapes and the typed floor.

    The floor doesn't depend on the surfaces' heights, though the box can. So the
    surfaces sampled over it don't move it, and sampling them anew when it moves
    settles after one round. Uses no numpy, so the browser's main thread can call it.
    """
    if not shapes and not implicit:
        return xdomain, ydomain
    if fixed is not None:
        return fixed[0], fixed[1]
    columns = _columns(xdomain, ydomain, shapes, implicit, True)
    x, y, _ = _cubed(columns, xdomain, ydomain).spans
    return x, y


def boxed(
    xdomain: tuple[float, float],
    ydomain: tuple[float, float],
    heights: Sequence[Span],
    shapes: Sequence[tuple[Span, Span, Span]],
    fixed: Spans | None = None,
    implicit: Sequence[Reach] = (),
) -> Boxed | None:
    """The box of a 3D window.

    `xdomain` and `ydomain` are the floor as last typed, or the default one. `heights`
    are the z spans of its surfaces, which stand over the floor `floored` gives, and
    `shapes` the x, y and z spans of its parametric surfaces, space curves and numeric
    shapes. `fixed` is a box typed into the window.

    Surfaces alone stand in a box whose floor is the typed one, with the z range pooled
    over them, as `pooled` says: each axis is stretched onto the cube independently.

    A parametric surface or a space curve is a shape in space, which only looks like
    itself at the same scale on all three axes: a sphere has to be round and a torus
    flat. So a window holding one fits the box to the shapes and the typed floor (if
    surfaces stand on it), each axis pooled like z, and then gives every axis the
    length of the longest, around its own middle. Surfaces in such a window are drawn
    at that scale too, over the whole floor of that box, which keeps the picture one
    picture, and are cut where they leave the box: a paraboloid beside a sphere would
    otherwise make the box as tall as the paraboloid, and the sphere a dot in it.

    If the middle range of some surface would be outside, leaving at most a sliver or a
    spike of it in the box, the box fits the surfaces' heights too, as it fits the
    shapes. That box can be wider than the floor the surfaces were sampled over, and
    they are left so: sampled over the wider floor, a surface that grows faster than
    the box, as a paraboloid does, would widen it again without end.

    `implicit` holds the reach of each implicit surface in the window, as
    `surface.reach` finds it when View all searches for it, or `UNREACHED`. An implicit
    surface is sampled over the box, and is a shape too, drawn at one scale on all
    three axes. Its span on an axis counts as a parametric surface's does. One found
    on two axes or more has a size, which the box takes: on an axis where it has no
    span, as along a cylinder, it gives only the middle, that of the typed floor on x
    and y and zero on z, as for z where nothing else gives the box a height. One found
    on a single axis, as a level plane is, has no size, and like one not found at all
    it stands in the box over the typed floor. So a window of implicit surfaces not
    searched for is a cube on the floor, from -5 to 5 on every axis to start with; one
    of a bounded implicit surface searched for is the box that holds it, and one of a
    cylinder is fitted across it, whichever axis it lies along.

    A typed box is the box as typed when shapes or implicit surfaces are in the window.
    Otherwise only its z is used, since the floor of a window of surfaces is the typed
    floor, which typing the box moved there.

    Returns None if nothing has a finite value. Uses no numpy, so the browser's main
    thread can call it.
    """
    if fixed is not None:
        if shapes or implicit:
            return Boxed(fixed)
        return Boxed((xdomain, ydomain, fixed[2]))
    if not shapes and not implicit:
        found = pooled(heights)
        if found is None:
            return None
        zrange, clipped = found
        return Boxed((xdomain, ydomain, zrange), clipped)
    columns = _columns(xdomain, ydomain, shapes, implicit, bool(heights))
    box = _cubed(columns, xdomain, ydomain)
    low, high = box.spans[2]
    if all(span.inner_low <= high and span.inner_high >= low for span in heights):
        return box
    columns[2].extend(heights)
    return _cubed(columns, xdomain, ydomain)


def _columns(
    xdomain: tuple[float, float],
    ydomain: tuple[float, float],
    shapes: Sequence[tuple[Span, Span, Span]],
    implicit: Sequence[Reach],
    floor: bool,
) -> list[list[Span]]:
    """The spans to pool on each axis for a box fitted to the shapes and the reach of
    the implicit surfaces, and to the typed floor on x and y if `floor`, or where an
    implicit surface found on fewer than two axes has no span."""
    columns: list[list[Span]] = [[shape[axis] for shape in shapes] for axis in range(3)]
    for reach in implicit:
        for axis, span in enumerate(reach):
            if span is not None:
                columns[axis].append(span)
    sizeless = [
        reach for reach in implicit if sum(span is not None for span in reach) < 2
    ]
    for axis, (low, high) in enumerate((xdomain, ydomain)):
        if floor or any(reach[axis] is None for reach in sizeless):
            columns[axis].append(Span(low, high, low, high))
    return columns


#: The narrowest a doubled or halved box may be on an axis, as a share of how far its
#: ends are from zero. Narrower, its samples and the numbers along its edges run into
#: the precision of floats, and halving it again would soon leave both ends one number.
NARROWEST = 1e-9


def scaled(spans: Spans, factor: float) -> Spans | None:
    """The box `factor` times as long on every axis, about its center: doubled or
    halved by the 3D window's buttons.

    None where the numbers can't hold that box: an axis halved narrower than `NARROWEST`
    allows, or an end too large to be a float. Such a box, once taken, could not be
    doubled or halved back. A box already that narrow, as one typed so, can still be
    doubled.
    """
    axes = []
    for low, high in spans:
        middle, half = (low + high) / 2, (high - low) / 2 * factor
        ends = (middle - half, middle + half)
        if not (math.isfinite(ends[0]) and math.isfinite(ends[1])):
            return None
        width = ends[1] - ends[0]
        if factor < 1 and width <= NARROWEST * (abs(ends[0]) + abs(ends[1])):
            return None
        axes.append(ends)
    x, y, z = axes
    return x, y, z


def _cubed(
    columns: list[list[Span]],
    xdomain: tuple[float, float],
    ydomain: tuple[float, float],
) -> Boxed:
    """The box holding the spans pooled on each axis, with one length on all three.

    An axis with nothing on it, as along a cylinder, has no length of its own, only a
    middle: that of the typed floor on x and y, and of the z range of an empty window
    on z. Where no axis has anything, the box has that range's length.
    """
    middles = [sum(xdomain) / 2, sum(ydomain) / 2, sum(DEFAULT_ZRANGE) / 2]
    lengths = []
    clipped = False
    for axis, column in enumerate(columns):
        found = pooled(column)
        if found is None:
            continue
        (low, high), cut = found
        middles[axis] = (low + high) / 2
        lengths.append(high - low)
        clipped |= cut
    side = max(lengths, default=DEFAULT_ZRANGE[1] - DEFAULT_ZRANGE[0])
    x, y, z = ((middle - side / 2, middle + side / 2) for middle in middles)
    return Boxed((x, y, z), clipped)


def home_range(width: float, height: float) -> Ranges:
    """The default framing for a canvas of this shape, with the origin centered.

    The y range is computed from the canvas shape rather than left to the aspect lock,
    which might widen either axis.
    """
    half = DEFAULT_HALF_WIDTH * max(height, 1.0) / max(width, 1.0)
    return (-DEFAULT_HALF_WIDTH, DEFAULT_HALF_WIDTH), (-half, half)


def framing(samples: Sequence[tuple[np.ndarray, np.ndarray]]) -> Ranges | None:
    """The rectangle holding all finite samples, or None if there are none.

    Used by `View all`. Plots with nothing to frame, such as regions, are left out by the
    caller.
    """
    import numpy as np

    masks = [np.isfinite(x) & np.isfinite(y) for x, y in samples]
    xs = [x[mask] for (x, _), mask in zip(samples, masks)]
    ys = [y[mask] for (_, y), mask in zip(samples, masks)]
    finite = [array for array in ys if array.size]
    if not finite:
        return None
    left = min(float(np.min(array)) for array in xs if array.size)
    right = max(float(np.max(array)) for array in xs if array.size)
    low = min(float(np.min(array)) for array in finite)
    high = max(float(np.max(array)) for array in finite)
    return (left, right), (low, high)


def fitting(xs: np.ndarray, ys: np.ndarray, view: Ranges) -> Ranges | None:
    """The rectangle fitting one plot's samples, if none of them is in view.

    Returns None if some sample is already visible, which is the usual case.
    """
    import numpy as np

    (left, right), (low, high) = view
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[keep], ys[keep]
    if not ys.size:
        return None
    inside = (xs >= left) & (xs <= right) & (ys >= low) & (ys <= high)
    if inside.any():
        return None
    return (float(np.min(xs)), float(np.max(xs))), (float(np.min(ys)), float(np.max(ys)))


def axis_at(low: float, high: float, pixel: float) -> float:
    """Where to draw an axis line: at zero, or at the nearest edge of the view.

    This keeps a reference line visible when the origin is out of view. It is clamped a
    pixel inside so the line doesn't fall on the boundary.
    """
    return min(max(0.0, low + pixel), high - pixel)


def polar(x: float, y: float, degrees: bool) -> tuple[float, float]:
    """Convert a point to polar radius and angle.

    The angle is in the unit the window's expressions use (degrees or radians).
    """
    import numpy as np

    turn = 180.0 / np.pi if degrees else 1.0
    return float(np.hypot(x, y)), float(np.arctan2(y, x)) * turn


class History:
    """The view history and the current position in it.

    Gestures push the current range before changing it, because range signals arrive
    after the change. As usual, moving somewhere new after stepping back discards the
    forward history.
    """

    def __init__(self) -> None:
        self._ranges: list[Ranges] = []
        self._at = 0

    def clear(self) -> None:
        self._ranges.clear()
        self._at = 0

    @property
    def last(self) -> Ranges | None:
        """The most recently pushed range."""
        return self._ranges[-1] if self._ranges else None

    def remember(self, current: Ranges) -> None:
        """Push the current range before something changes it."""
        del self._ranges[self._at :]
        if not self._ranges or self._ranges[-1] != current:
            self._ranges.append(current)
        self._at = len(self._ranges)

    def step(self, direction: int, current: Ranges) -> Ranges | None:
        """The range one step back or forward, or None if there is none."""
        if direction < 0 and self._at == len(self._ranges):
            # On the first step back, save the current range so we can step forward to it.
            self.remember(current)
            self._at = len(self._ranges) - 1
        at = self._at + direction
        if not 0 <= at < len(self._ranges):
            return None
        self._at = at
        return self._ranges[at]
