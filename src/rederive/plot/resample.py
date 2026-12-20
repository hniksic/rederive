"""Resampling policy: when a plot is sampled again, and the sampling job for it.

Sampling is done in screen space and repeated, debounced, on every view change, so
zooming in reveals detail such as spikes narrower than a pixel. A window that was
panned, zoomed, resized or reframed gets a job here, passes it to the session's
sampler, and draws the result if it still matches the current view.

These rules are shared by both backends:

**Every kind uses one job and one key.** A function is sampled over the abscissa, a
parametric or polar curve over its parameter (with error measured as distance in the
plane), and a field over a grid at half the canvas resolution. Jobs are keyed by window
and plot, so all kinds are debounced the same way.

**Every kind is read in the window's coordinates.** A plot read in polar coordinates
(see `Plot.reread`) has its pair, its points and its fields placed in the plane by
them, so it is sampled in the plane as any other plot is.

**Data plots are not resampled on view changes.** The drawing side clips and
downsamples them itself. A slider they hold does have them evaluated again.

**A plot is sampled at its sliders' values.** They are the last arguments of its closure
(see `evaluate.slid`), so a slider that moves costs a sampling and no conversion.

**A job reads everything it needs up front.** It runs elsewhere (a thread or worker),
by which time the view may have changed or the plot may be gone, so it captures values
and touches no window.

Each plot has a generation counter; results of a job from an outdated generation are
dropped.

`evaluate` is imported inside the job builders, so the browser's main thread can use
this module's policy without loading numpy.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rederive.plot import view
from rederive.plot.model import (
    DEFAULT_TURN,
    DEFAULT_TURN_DEGREES,
    FIELDS,
    TURN_SPELLED,
    Plot,
    aligned,
)
from rederive.plot.protocol import PARAMETRIZED, SPATIAL, PlotKind

__all__ = ["grid_job", "job", "keyed", "reach_job", "volume_count", "wanted"]

#: Delay after the last view change before resampling: long enough that a drag causes
#: one resample rather than sixty, short enough to feel immediate on release.
RESAMPLE_DELAY_MS = 100

#: Resolution of the grid for implicit curves and regions, as a fraction of the canvas
#: resolution, and the maximum points per axis. Half resolution suffices because
#: marching squares interpolates within a cell, so contours are still smooth.
GRID_SHARE = 0.5
MAX_GRID = 512

#: The most points per axis of a grid evaluated point by point, for a field and for a
#: surface. Each point runs the expression's programs, at a fraction of a millisecond
#: or more where numpy takes nanoseconds, so the grids are coarser: a 64 by 64 field is
#: 4096 points, a 32 by 32 surface 1024.
POINTWISE_FIELD = 64
POINTWISE_SURFACE = 32

#: The most samples per axis of an implicit surface, which is sampled over a volume: a
#: grid may be 256, which is 16.7 million points in three dimensions. Evaluated
#: point by point, a 16 by 16 by 16 volume is 4096 points, as many as a field.
VOLUME_GRID = 128
POINTWISE_VOLUME = 16

#: The coarsest grid an implicit surface is sampled on to keep its mesh small.
COARSEST_VOLUME = 8

#: The samples per axis of the coarse grids View all searches for an implicit surface
#: on (see `surface.reach`), and of those evaluated point by point.
REACH_GRID = 32
POINTWISE_REACH = 16


def keyed(window: int, plot: Plot) -> tuple[int, int]:
    """The job key of a plot in a window; a resample replaces the job with this key."""
    return (window, id(plot))


def wanted(plot: Any) -> bool:
    """Whether a view change asks this plot to be sampled again."""
    return not (plot.kind is PlotKind.DATA and plot.xs.size) or (
        getattr(plot.closure, "values", ()) != plot.slider_values
    )


def job(
    plot: Any,
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size: tuple[float, float],
    degrees: bool = False,
) -> Callable[..., Any]:
    """The sampling job for a 2D plot over a view.

    The result depends on the plot kind: the closure and a pair of arrays for a function
    or data plot, a sampled path for a parametric or polar curve, grids for a field.
    """
    from rederive.plot import evaluate

    node, context = plot.node, plot.context
    pointwise = getattr(plot, "pointwise", False)
    if plot.kind in FIELDS:
        return _field(plot, xrange, yrange, size, degrees)
    if plot.kind in PARAMETRIZED:
        return _curve(plot, xrange, yrange, size, degrees)
    if plot.kind is PlotKind.DATA:
        return _points(plot, degrees)
    names, closure, held = plot.arguments, plot.closure, plot.slider_values

    def work(report: Callable[..., None]) -> Any:
        made = closure
        if made is None:
            made = evaluate.closure(node, context, names, pointwise)
        made = evaluate.slid(made, held)
        evaluate.budgeted(made)
        xs, ys = evaluate.sample_adaptive(made, xrange, yrange, size, report=report)
        return made, xs, ys

    return work


def grid_job(
    surface: Any,
    xdomain: tuple[float, float],
    ydomain: tuple[float, float],
    grid: tuple[int, int],
    box: view.Spans | None = None,
) -> Callable[..., Any]:
    """The sampling job for a 3D plot: a surface over a domain, a parametric surface
    or space curve over its own parameters, an implicit surface over the box, or the
    points of a numeric shape, which are evaluated once.

    This is the only evaluation in a 3D window. Camera moves never re-evaluate; only
    typing a new box, grid or parameter range does, and for a surface, anything that
    moves the floor of the box, for an implicit surface anything that moves the box.

    The answer is the closure, the samples of the two horizontal axes or the
    parameters, the values (heights, or points with a last axis of three), the refined
    boundary, and the parameter ranges sampled over (none for a surface). An implicit
    surface's answer is the closure, the samples of the three axes, the values of
    `u - v` over them, and the box it was sampled over: `box`, or without one the box
    of a window holding it alone. A numeric shape has its `evaluate.Figure` for a
    closure, and that figure's grids and points for samples and values.
    """
    from rederive.plot import evaluate

    if surface.kind is PlotKind.POINTS:
        return _figure(surface)
    if surface.kind in SPATIAL:
        return _spatial(surface, grid)
    if surface.kind is PlotKind.IMPLICIT_SURFACE:
        if box is None:
            alone = view.boxed(xdomain, ydomain, (), (), implicit=[view.UNREACHED])
            assert alone is not None
            box = alone.spans
        return _volume(surface, box, grid)
    node, context, names = surface.node, surface.context, surface.arguments
    pointwise = getattr(surface, "pointwise", False)
    made, held = surface.closure, surface.slider_values
    nx, ny = grid
    if pointwise:
        nx, ny = min(nx, POINTWISE_SURFACE), min(ny, POINTWISE_SURFACE)

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.closure(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        evaluate.budgeted(f)
        xs, ys, values = evaluate.grid_eval(f, xdomain, ydomain, nx, ny)
        boundary = evaluate.grid_boundary(f, xs, ys, values)
        return f, xs, ys, values, boundary, (), ()

    return work


def _figure(plot: Any) -> Callable[..., Any]:
    """The job for a numeric shape, which evaluates its points the first time."""
    from rederive.plot import evaluate

    node, context, pointwise = plot.node, plot.context, plot.pointwise
    made = getattr(plot, "closure", None)
    names, held = plot.arguments, plot.slider_values

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.shapes(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        found = f()
        return f, found.grids, None, found.points, None, (), ()

    return work


def _spatial(plot: Any, grid: tuple[int, int]) -> Callable[..., Any]:
    """The sampling job for a parametric surface or a space curve.

    Each is sampled over its own parameter ranges, not the window's domain: a surface
    over the window's grid, a space curve adaptively (see `evaluate.sample_space`).
    Bounds typed in the parameter fields arrive as expressions and are evaluated here,
    and a pair that is no range keeps the one before. The ranges come back with their
    ends' exact values, for the fields to show (see `model.entered`).
    """
    from rederive.plot import evaluate

    node, context = plot.node, plot.context
    pointwise = getattr(plot, "pointwise", False)
    names, held = plot.arguments, plot.slider_values
    made = getattr(plot, "closure", None)
    known, pending = plot.limits, plot.bounds
    spelled = aligned([end for span in known for end in span], plot.spelled)
    curve = plot.kind is PlotKind.SPACE_CURVE
    nu, nv = grid
    if pointwise:
        nu, nv = min(nu, POINTWISE_SURFACE), min(nv, POINTWISE_SURFACE)

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.spatial(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        evaluate.budgeted(f)
        ranges, exact = list(known), list(spelled)
        if pending is not None:
            for at in range(len(ranges)):
                lower = evaluate.bound(pending[2 * at], context, exact[2 * at])
                upper = evaluate.bound(pending[2 * at + 1], context, exact[2 * at + 1])
                if upper[0] > lower[0]:
                    ranges[at] = (lower[0], upper[0])
                    exact[2 * at : 2 * at + 2] = lower, upper
        if curve:
            ts, points = evaluate.sample_space(f, ranges[0])
            return f, ts, None, points, None, tuple(ranges), tuple(exact)
        us, vs, points = evaluate.grid_eval(f, ranges[0], ranges[1], nu, nv)
        boundary = evaluate.grid_boundary(f, us, vs, points)
        return f, us, vs, points, boundary, tuple(ranges), tuple(exact)

    return work


def volume_count(surface: Any, grid: tuple[int, int]) -> int:
    """The samples per axis an implicit surface is asked for: the finer of the grid's
    two counts, at most `VOLUME_GRID`, or `POINTWISE_VOLUME` evaluated point by
    point."""
    pointwise = getattr(surface, "pointwise", False)
    return min(max(grid), POINTWISE_VOLUME if pointwise else VOLUME_GRID)


def _volume(surface: Any, box: view.Spans, grid: tuple[int, int]) -> Callable[..., Any]:
    """The sampling job for an implicit surface: `u - v` over the box, with
    `volume_count` samples on each axis.

    A surface that folds often, such as `SIN(x*y*z) = 0`, or a field that is noise,
    would make millions of triangles on a fine grid, more than the browser's worker
    has memory for. So the triangles are counted first, which is cheap, and where
    there would be more than `surface.MOST_TRIANGLES`, the box is sampled again more
    coarsely until they fit.
    """
    from rederive.plot import evaluate
    from rederive.plot import surface as geometry

    node, context = surface.node, surface.context
    names, held = surface.arguments, surface.slider_values
    pointwise = getattr(surface, "pointwise", False)
    made = getattr(surface, "closure", None)
    count = volume_count(surface, grid)

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.difference(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        evaluate.budgeted(f)
        side = count
        while True:
            xs, ys, zs, values = evaluate.volume_eval(f, *box, side)
            many = geometry.triangles(values)
            if many <= geometry.MOST_TRIANGLES or side <= COARSEST_VOLUME:
                return f, xs, ys, zs, values, box
            # A surface's triangles grow with the square of the samples per side.
            fewer = int(side * 0.95 * (geometry.MOST_TRIANGLES / many) ** 0.5)
            side = max(COARSEST_VOLUME, min(side - 1, fewer))

    return work


def reach_job(surface: Any, start: view.Spans) -> Callable[..., Any]:
    """The job that searches for where an implicit surface is, starting from the box
    `start`, for View all to fit the box to it.

    The answer is the closure and the surface's reach, as `surface.reach` finds it on
    grids of `REACH_GRID` to a side, or `POINTWISE_REACH` evaluated point by point.
    """
    from rederive.plot import evaluate
    from rederive.plot import surface as geometry

    node, context = surface.node, surface.context
    names, held = surface.arguments, surface.slider_values
    pointwise = getattr(surface, "pointwise", False)
    made = getattr(surface, "closure", None)
    count = POINTWISE_REACH if pointwise else REACH_GRID

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.difference(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        return f, geometry.reach(f, start, count)

    return work


def _curve(
    plot: Any,
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size: tuple[float, float],
    degrees: bool,
) -> Callable[..., Any]:
    """The sampling job for a parametric or polar curve.

    The closures are built once and kept on the plot, so zooming resamples without
    calling sympy. The first sampling is over one full turn. Bounds typed in the range
    fields arrive as expressions (e.g. `-π`) and are evaluated here once. The range
    comes back with its ends' exact values, for the fields to show (see
    `model.entered`).

    The pair kept is the curve's coordinates, which the window's coordinates place in
    the plane (see `evaluate.placed`). A polar curve's are made of its expression's
    closure, which is kept too, since the readout and trace show its value.
    """
    from rederive.plot import evaluate

    pointwise = getattr(plot, "pointwise", False)
    made, inner, known = plot.pair, plot.closure, plot.trange
    spelled = aligned(known, plot.spelled)
    pending, polar = plot.bounds, plot.polar
    curve = plot.curve if plot.kind is PlotKind.POLAR else None
    node, context = plot.node, plot.context
    names, held = plot.arguments, plot.slider_values
    turn = DEFAULT_TURN_DEGREES if degrees else DEFAULT_TURN

    def work(report: Callable[..., None]) -> Any:
        pair, closure, trange, exact = made, inner, known, spelled
        if pair is None:
            trange = (-turn, turn)
            exact = aligned(trange, TURN_SPELLED)
        if curve is not None:
            if closure is None:
                closure = evaluate.closure(curve.expression, context, names, pointwise)
            closure = evaluate.slid(closure, held)
            pair = evaluate.polar_curve(closure, curve.angle)
        else:
            if pair is None:
                pair = evaluate.pair(node, context, names, pointwise)
            pair = evaluate.slid(pair, held)
        for one in (closure, pair[0]):
            if one is not None:
                evaluate.budgeted(one)
        if pending is not None:
            low = evaluate.bound(pending[0], context, exact[0])
            high = evaluate.bound(pending[1], context, exact[1])
            if high[0] > low[0]:
                trange, exact = (low[0], high[0]), (low, high)
        horizontal, vertical = evaluate.placed(pair, polar, degrees)
        sampled = evaluate.sample_curve(
            horizontal, vertical, trange, xrange, yrange, size, report=report
        )
        return pair, closure, sampled, trange, exact

    return work


def _points(plot: Any, degrees: bool) -> Callable[..., Any]:
    """The sampling job for a data plot: its points, which in polar coordinates are
    `[r, θ]`, as Derive reads them."""
    from rederive.plot import evaluate

    node, context, polar = plot.node, plot.context, plot.polar
    pointwise = getattr(plot, "pointwise", False)
    made, names, held = plot.closure, plot.arguments, plot.slider_values

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            f = evaluate.table(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        xs, ys = f()
        if polar:
            xs, ys = evaluate.polar_points(xs, ys, degrees)
        return f, xs, ys

    return work


def _field(
    plot: Any,
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    size: tuple[float, float],
    degrees: bool,
) -> Callable[..., Any]:
    """The sampling job for an implicit curve or a region.

    Both are fields evaluated over the visible rectangle and recomputed whenever the
    view changes, so zooming into a contour reveals detail rather than magnifying it.
    The grid is at half the canvas resolution (see `GRID_SHARE`).

    The answer is the closure and the grids it was evaluated over: one in Cartesian
    coordinates and for a region, and for an implicit curve in polar coordinates those
    `evaluate.polar_grids` makes, whose contours together are the curve.
    """
    from rederive.plot import evaluate

    node, context = plot.node, plot.context
    pointwise = getattr(plot, "pointwise", False)
    names, held = plot.arguments, plot.slider_values
    made = plot.closure
    implicit = plot.kind is PlotKind.IMPLICIT
    polar = plot.polar
    most = POINTWISE_FIELD if pointwise else MAX_GRID
    nx = int(min(max(size[0] * GRID_SHARE, 2), most))
    ny = int(min(max(size[1] * GRID_SHARE, 2), most))

    def work(_report: Callable[..., None]) -> Any:
        f = made
        if f is None:
            reading = evaluate.difference if implicit else evaluate.mask
            f = reading(node, context, names, pointwise)
        f = evaluate.slid(f, held)
        evaluate.budgeted(f)
        if polar:
            grids = evaluate.polar_grids(f, xrange, yrange, nx, ny, degrees, implicit)
        else:
            grids = (evaluate.grid_eval(f, xrange, yrange, nx, ny),)
        return f, grids

    return work
