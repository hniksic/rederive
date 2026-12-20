"""Surface geometry: the bounding box, mesh, wireframe and shading.

This module computes, without any toolkit, everything a 3D window draws: where data
coordinates land in the box, which faces survive holes in the domain, where the mesh
ends, and how bright each vertex is. Windows just upload the result, so another backend
(three.js) can draw exactly the same vertices, triangles and colors.

**The box is a fixed cube, not shaped by the data.** Each of the three ranges is
stretched onto it independently. So a surface with a tiny or huge z range still reads
as a shape, `f` and `100*f` look the same, and a camera framing one surface frames
any. The numbers along the box edges show the actual values. Parametric surfaces and
space curves are shapes in space rather than heights, so a window holding one gives
the three ranges one length (see `view.boxed`), and they are drawn at one scale. The
box is sized by them and the domain, and surfaces beside them are cut at its walls. A
shape given as numeric points is one too, and is always wholly inside. An
implicit surface, an equation in three variables, is a shape too, but it is sampled
over the box, and cut out of that grid by marching cubes; it sizes the box only once
View all has searched for where it is (see `reach`).

**The z range follows the data, within reason.** It autoscales to the finite values of
all surfaces in the window, but if a spike would flatten everything else, it is clipped
to the 1st-99th percentile. Vertices outside the clip are dropped like non-real ones,
so the spike isn't drawn flattened against the lid.

**Holes are holes, and the mesh ends where the surface does.** `SQRT(1-x^2-y^2)` is a
dome over the unit disc and nothing outside it. Faces are kept only where the surface
is real, and cells crossed by the domain's edge are filled up to the boundary refined
by the sampler, so the dome's rim is a circle rather than a staircase. A parametric
surface is meshed the same way over its parameters, with a cell kept where its point is
real, and its edge refined in the parameters.

**A parametric surface has no up side.** A height field's normal points up, so its
light comes from its slopes. A parametric surface's normal comes from its parameter
grid, and points to one side or the other depending on how it is parametrized; a
sphere over a full turn of both angles covers itself twice, once each way. So its
light depends only on the angle between the normal and the light, not on the side it
falls on, and the two coverings, like the two sides of a sheet, are lit alike. An
implicit surface's normal, the gradient of `u - v`, points to whichever side `u` is
the greater, which says nothing about the shape, so it is lit the same way.

**A numeric shape is its panels.** Nothing lies between the points of a shape given as
numbers but the panels that join them, so each panel is flat and has one light, and every
line of its grid is drawn. Its parts have colors of their own, so the arrays of its
`Drawing` say which part a point belongs to, and which lines stand by themselves rather
than on panels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rederive.plot import contour, evaluate
from rederive.plot.appearance import LIGHT, UPRIGHT_SLACK
from rederive.plot.protocol import PlotKind
from rederive.plot.view import PERCENTILES, UNREACHED, Reach, Span, Spans, pooled

__all__ = [
    "Box",
    "Drawing",
    "brightened",
    "carved",
    "drawing",
    "edged",
    "extent",
    "extents",
    "mesh",
    "paneled",
    "patch",
    "patch_wire",
    "path",
    "place",
    "rays",
    "reach",
    "spanned",
    "floored",
    "ticks",
    "triangles",
    "upright",
    "wire",
]

#: The side of the cube surfaces are drawn in, and half of it, where the walls are. In
#: world units, which have no meaning beyond this.
WORLD = 10.0
HALF = WORLD / 2

#: Vertex brightness parameters. Half the brightness comes from height (from `DIM` at
#: the floor to 1 at the lid) and half from a fixed light, which makes folds visible
#: where height alone would not. The light is baked into vertex colors rather than
#: computed by a shader, so the mesh needs no normals. Its direction is in
#: `plot.appearance`, shared with the page.
DIM = 0.30
AMBIENT = 0.20
HEIGHT_SHARE = 0.5

#: Target number of wireframe lines in each direction. Drawing every grid line would
#: be gray fuzz, so only every k-th row and column is drawn, each at full sample
#: resolution. A finer grid therefore makes lines smoother rather than more numerous.
WIRE_LINES = 20

#: Brightness of the mesh lines drawn over a shaded surface: its own color, dark, the
#: same along every line, so the lines read as drawn on the faces rather than lit with
#: them.
EDGE = 0.16

#: Half the length of the three strokes crossing at a single point of a numeric shape,
#: in world units.
MARK = 0.17

#: Target number of tick marks per axis.
TICKS = 5

#: The most times `reach` doubles the box on an axis while searching for where an
#: implicit surface is. Six doublings look 64 times as far as the box it starts from.
REACH_DOUBLINGS = 6


@dataclass(frozen=True)
class Box:
    """The x, y and z ranges mapped onto the cube.

    Everything drawn is placed through this mapping, so the axis numbers and geometry
    always agree. The cube is the same whatever the ranges, so neither a small z range
    nor an elongated domain distorts the picture.
    """

    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    @property
    def center(self) -> tuple[float, float, float]:
        return tuple(float(low + high) / 2 for low, high in (self.x, self.y, self.z))

    @property
    def lengths(self) -> tuple[float, float, float]:
        return tuple(float(high - low) for low, high in (self.x, self.y, self.z))

    @property
    def spans(self) -> Spans:
        return self.x, self.y, self.z

    def across(self, values: Any) -> np.ndarray:
        return place(values, self.x, WORLD)

    def along(self, values: Any) -> np.ndarray:
        return place(values, self.y, WORLD)

    def up(self, values: Any) -> np.ndarray:
        return place(values, self.z, WORLD)


def place(values: Any, span: tuple[float, float], length: float) -> np.ndarray:
    """Map data coordinates in `span` onto `length` world units, centered at zero."""
    low, high = float(span[0]), float(span[1])
    width = high - low
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(width) or width == 0:
        return np.zeros_like(array)
    return length * ((array - low) / width - 0.5)


def spanned(values: np.ndarray) -> Span | None:
    """The full and percentile z ranges of one grid's finite values.

    `plot/view.py`'s `pooled` then combines them over all surfaces in the window and
    decides whether to clip.

    Returns None if there are no finite values.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    finite = flat[np.isfinite(flat)]
    if not finite.size:
        return None
    inner = np.percentile(finite, PERCENTILES)
    return Span(
        low=float(np.min(finite)),
        high=float(np.max(finite)),
        inner_low=float(inner[0]),
        inner_high=float(inner[1]),
    )


def extents(
    points: np.ndarray, whole: bool = False
) -> tuple[Span, Span, Span] | None:
    """The x, y and z spans of a parametric surface's, space curve's or numeric shape's
    points.

    `view.boxed` pools them over the window into its box. Returns None if no point is
    real. With `whole`, the full ranges stand for the percentile ranges too, so that the
    box isn't clipped to fewer of the points: a point given as numbers that is far from
    the others is no spike.
    """
    flat = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if not len(flat):
        return None
    x, y, z = (spanned(flat[:, axis]) for axis in range(3))
    assert x is not None and y is not None and z is not None
    if whole:
        x, y, z = (Span(one.low, one.high, one.low, one.high) for one in (x, y, z))
    return x, y, z


def extent(arrays: Sequence[np.ndarray]) -> tuple[tuple[float, float], bool] | None:
    """The box's z range for these arrays, and whether it was clipped.

    Combines `spanned` and `pooled`, for callers that have all the arrays. (The browser
    keeps the arrays and the box in different interpreters, so it calls them
    separately.)
    """
    spans = [span for span in (spanned(array) for array in arrays) if span is not None]
    return pooled(spans)


def mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    box: Box,
    boundary: evaluate.Boundary | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A surface's vertices in the box, its faces, and per-vertex shading.

    A cell is kept as a whole face if all four corners are real, finite and inside the
    box. A cell crossed by the domain's edge is filled up to the boundary instead of
    dropped: its defined corners plus the refined crossings in `boundary` form a
    triangle, quadrilateral or pentagon (the marching-squares cases), so the mesh ends
    where the surface does. Then partial cells are trimmed to the box's z range by
    linear interpolation along their edges. This needs no evaluation, since the box
    changes on the Qt thread, and it also handles boundary vertices whose limit is
    unbounded. Without `boundary`, cells crossed by the domain's edge are dropped, but
    clip trimming still happens.

    Unused grid corners keep their vertex (unreferenced, so not drawn), since
    renumbering would cost more than it saves.

    Shading is computed here from the same array (height and slope), so the drawing
    needs no normals or lighting. Boundary vertices are off the grid, so their light
    is interpolated along their edge.
    """
    zs = np.asarray(values, dtype=np.float64)
    if zs.ndim != 2 or zs.shape[0] < 2 or zs.shape[1] < 2:
        return np.empty((0, 3), dtype=np.float32), _no_faces(), np.empty(0)
    finite = np.isfinite(zs)
    low, high = box.z
    inside = finite & (zs >= low) & (zs <= high)
    heights = np.clip((zs - low) / (high - low), 0.0, 1.0)
    lit = _lit(np.where(finite, box.up(zs), np.nan))
    shading = HEIGHT_SHARE * (DIM + (1.0 - DIM) * heights) + (1.0 - HEIGHT_SHARE) * lit
    upright = np.where(inside, box.up(zs), -HALF)
    across, along = np.meshgrid(box.across(xs), box.along(ys), indexing="ij")
    vertexes = np.stack([across, along, upright], axis=-1).reshape(-1, 3)
    index = np.arange(zs.size).reshape(zs.shape)
    whole = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
    corners = [
        index[:-1, :-1][whole],
        index[1:, :-1][whole],
        index[1:, 1:][whole],
        index[:-1, 1:][whole],
    ]
    faces = np.concatenate(
        [
            np.stack(corners[:3], axis=1),
            np.stack([corners[0], corners[2], corners[3]], axis=1),
        ]
    )
    gained, patches = _partial(
        xs, ys, zs, finite, whole, shading, lit, boundary, box, offset=zs.size
    )
    # Vertices without a value are unreferenced, but their shading must still be a
    # number.
    flat = np.nan_to_num(shading, nan=DIM).reshape(-1)
    if gained:
        points = np.array(gained, dtype=np.float64)
        placed = np.stack(
            [box.across(points[:, 0]), box.along(points[:, 1]), box.up(points[:, 2])],
            axis=1,
        )
        vertexes = np.concatenate([vertexes, placed])
        flat = np.concatenate([flat, points[:, 3]])
        patched = np.array(patches, dtype=np.int64)
        faces = np.concatenate([faces, patched]) if faces.size else patched
    return (
        vertexes.astype(np.float32),
        faces.astype(np.uint32) if faces.size else _no_faces(),
        flat,
    )


#: The corners of a grid cell in perimeter order from the lower left, so that edge k
#: runs from corner k to corner k+1.
CELL = ((0, 0), (1, 0), (1, 1), (0, 1))


def _partial(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    finite: np.ndarray,
    whole: np.ndarray,
    shading: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary | None,
    box: Box,
    offset: int,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[int, int, int]]]:
    """Fill the cells that aren't whole faces, as far as the surface extends.

    These are cells crossed by the domain's edge (filled from their defined corners
    and the refined crossings) and cells cut by the clip planes. Both are handled by
    building the defined polygon and then trimming it to the box's z, so boundary
    vertices are trimmed like any other. Cells entirely above or below the box are
    skipped.

    Returns the new vertices as (x, y, z, shade) in data coordinates, and their
    triangles, indexed from `offset`.
    """
    low, high = box.z
    quads = finite[:-1, :-1] & finite[1:, :-1] & finite[1:, 1:] & finite[:-1, 1:]
    some = finite[:-1, :-1] | finite[1:, :-1] | finite[1:, 1:] | finite[:-1, 1:]
    over, under = zs > high, zs < low
    gone = (over[:-1, :-1] & over[1:, :-1] & over[1:, 1:] & over[:-1, 1:]) | (
        under[:-1, :-1] & under[1:, :-1] & under[1:, 1:] & under[:-1, 1:]
    )
    cells = some & ~whole & ~gone
    if boundary is None:
        cells &= quads
    points: list[tuple[float, float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for i, j in zip(*np.nonzero(cells)):
        filled = _filled(
            int(i), int(j), xs, ys, zs, finite, shading, lit, boundary, box.z
        )
        for polygon in filled:
            trimmed = _trimmed(polygon, low, high)
            if len(trimmed) < 3:
                continue
            base = offset + len(points)
            points.extend(trimmed)
            faces.extend(
                (base, base + k, base + k + 1) for k in range(1, len(trimmed) - 1)
            )
    return points, faces


def _filled(
    i: int,
    j: int,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    finite: np.ndarray,
    shading: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary | None,
    zspan: tuple[float, float],
) -> list[list[tuple[float, float, float, float]]]:
    """The marching-squares fill of a partial cell, as polygons in data space.

    The defined corners in perimeter order, with the refined crossing inserted on each
    edge that straddles the domain boundary. One, two or three defined corners give a
    triangle, quadrilateral or pentagon; four give the whole quad for clipping. The
    ambiguous case (two diagonal corners) always becomes two separate triangles, since
    consistency matters more than guessing the topology. If a straddling edge has no
    crossing, the cell is left unfilled.
    """
    kept = [bool(finite[i + di, j + dj]) for di, dj in CELL]
    corner = [
        (
            float(xs[i + di]),
            float(ys[j + dj]),
            float(zs[i + di, j + dj]),
            float(shading[i + di, j + dj]),
        )
        for di, dj in CELL
    ]
    crossing: list[tuple[float, float, float, float] | None] = [None] * 4
    for k in range(4):
        if kept[k] != kept[(k + 1) % 4]:
            crossing[k] = _crossing(i, j, k, xs, ys, lit, boundary, zspan)
            if crossing[k] is None:
                return []
    if sum(kept) == 2 and kept[0] == kept[2]:
        first = 0 if kept[0] else 1
        return [
            [crossing[(c + 3) % 4], corner[c], crossing[c]]
            for c in (first, first + 2)
        ]
    polygon: list[tuple[float, float, float, float]] = []
    for k in range(4):
        if kept[k]:
            polygon.append(corner[k])
        if crossing[k] is not None:
            polygon.append(crossing[k])
    return [polygon] if len(polygon) >= 3 else []


def _crossing(
    i: int,
    j: int,
    k: int,
    xs: np.ndarray,
    ys: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary | None,
    zspan: tuple[float, float],
) -> tuple[float, float, float, float] | None:
    """The refined boundary point on edge `k` of cell `(i, j)`, with its shade.

    The point is off the grid, so the height part of its shade comes from its own z,
    and the light part is interpolated between the edge's two grid ends.
    """
    if boundary is None:
        return None
    if k % 2 == 0:  # an edge running along x, at y[j] or y[j+1]
        row = j if k == 0 else j + 1
        x = float(boundary.across[i, row])
        z = float(boundary.across_z[i, row])
        if not np.isfinite(x):
            return None
        t = (x - float(xs[i])) / (float(xs[i + 1]) - float(xs[i]))
        ends = (float(lit[i, row]), float(lit[i + 1, row]))
        y = float(ys[row])
    else:  # an edge running along y, at x[i+1] or x[i]
        column = i + 1 if k == 1 else i
        y = float(boundary.along[column, j])
        z = float(boundary.along_z[column, j])
        if not np.isfinite(y):
            return None
        t = (y - float(ys[j])) / (float(ys[j + 1]) - float(ys[j]))
        ends = (float(lit[column, j]), float(lit[column, j + 1]))
        x = float(xs[column])
    low, high = zspan
    light = (1.0 - t) * ends[0] + t * ends[1]
    ramp = min(max((z - low) / (high - low), 0.0), 1.0)
    shade = HEIGHT_SHARE * (DIM + (1.0 - DIM) * ramp) + (1.0 - HEIGHT_SHARE) * light
    return (x, y, z, shade)


def _trimmed(
    polygon: list[tuple[float, float, float, float]],
    low: float,
    high: float,
) -> list[tuple[float, float, float, float]]:
    """`polygon` clipped to the box's z range.

    Crossings are linearly interpolated in all components (position and shade), with
    no evaluation, so this can run on the Qt thread whenever the box changes. The
    result is convex, since the vertices lie on a convex cell's rim, so a fan can
    triangulate it.
    """
    for bound, sign in ((low, 1.0), (high, -1.0)):
        kept: list[tuple[float, float, float, float]] = []
        for at, point in enumerate(polygon):
            previous = polygon[at - 1]
            in_point = sign * (point[2] - bound) >= 0.0
            in_previous = sign * (previous[2] - bound) >= 0.0
            if in_point != in_previous:
                t = (bound - previous[2]) / (point[2] - previous[2])
                kept.append(
                    tuple((1.0 - t) * p + t * q for p, q in zip(previous, point))
                )
            if in_point:
                kept.append(point)
        polygon = kept
        if len(polygon) < 3:
            return []
    return polygon


def wire(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    box: Box,
    boundary: evaluate.Boundary | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A surface as a wireframe of its sample grid, with shading.

    Returns segments along the grid's rows and columns, one per grid step, for a
    `GLLinePlotItem` in `'lines'` mode: consecutive point pairs are segments, with a
    shade per point computed as for the solid. (`drawEdges` would draw the triangle
    diagonals too.)

    Only every k-th row and column is drawn, about `WIRE_LINES` each way, at full
    sample resolution.

    A segment is kept under the same rule as faces: both ends real, finite and inside
    the box's z, so holes and clip edges match the solid. A non-real end is replaced by
    the refined crossing from `boundary`. An end outside the box's z is trimmed to the
    clip plane by the same interpolation used for faces, which also handles boundary
    ends whose limit is unbounded.
    """
    zs = np.asarray(values, dtype=np.float64)
    if zs.ndim != 2 or zs.shape[0] < 2 or zs.shape[1] < 2:
        return np.empty((0, 3), dtype=np.float32), np.empty(0)
    finite = np.isfinite(zs)
    low, high = box.z
    heights = np.clip((zs - low) / (high - low), 0.0, 1.0)
    lit = _lit(np.where(finite, box.up(zs), np.nan))
    shading = HEIGHT_SHARE * (DIM + (1.0 - DIM) * heights) + (1.0 - HEIGHT_SHARE) * lit
    points: list[tuple[float, float, float, float]] = []
    for i in _drawn(zs.shape[0]):
        for j in range(zs.shape[1] - 1):
            _strand(
                points, i, j, False, xs, ys, zs, finite, shading, lit, boundary, box.z
            )
    for j in _drawn(zs.shape[1]):
        for i in range(zs.shape[0] - 1):
            _strand(
                points, i, j, True, xs, ys, zs, finite, shading, lit, boundary, box.z
            )
    if not points:
        return np.empty((0, 3), dtype=np.float32), np.empty(0)
    data = np.array(points, dtype=np.float64)
    placed = np.stack(
        [box.across(data[:, 0]), box.along(data[:, 1]), box.up(data[:, 2])], axis=1
    )
    return placed.astype(np.float32), data[:, 3]


def _drawn(count: int) -> list[int]:
    """The indices of rows or columns drawn by the wireframe: every k-th, and the last.

    The step gives about `WIRE_LINES` lines. The last is always included so the
    wireframe reaches the grid's edge on every side.
    """
    step = max(1, round((count - 1) / WIRE_LINES))
    picked = list(range(0, count, step))
    if picked[-1] != count - 1:
        picked.append(count - 1)
    return picked


def _strand(
    points: list[tuple[float, float, float, float]],
    i: int,
    j: int,
    across: bool,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    finite: np.ndarray,
    shading: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary | None,
    zspan: tuple[float, float],
) -> None:
    """Append the visible part of one wireframe segment to `points`.

    The segment runs from sample `(i, j)` to the next sample along x (`across`) or y,
    in data coordinates with a shade per end. A non-real end is replaced by the refined
    crossing from `_crossing`, so boundary points match the mesh exactly; if there is
    no crossing, the segment is dropped. The rest is trimmed to the box's z.
    """
    if across:
        ends = (i, j), (i + 1, j)
        cell, k = ((i, j), 0) if j + 1 < zs.shape[1] else ((i, j - 1), 2)
    else:
        ends = (i, j), (i, j + 1)
        cell, k = ((i, j), 3) if i + 1 < zs.shape[0] else ((i - 1, j), 1)
    kept = bool(finite[ends[0]]), bool(finite[ends[1]])
    if not any(kept):
        return

    def corner(at: tuple[int, int]) -> tuple[float, float, float, float]:
        return (float(xs[at[0]]), float(ys[at[1]]), float(zs[at]), float(shading[at]))

    if all(kept):
        segment = corner(ends[0]), corner(ends[1])
    else:
        crossing = _crossing(cell[0], cell[1], k, xs, ys, lit, boundary, zspan)
        if crossing is None:
            return
        segment = (corner(ends[0]), crossing) if kept[0] else (crossing, corner(ends[1]))
    trimmed = _trimmed_segment(segment[0], segment[1], *zspan)
    if trimmed is not None:
        points.extend(trimmed)


def _trimmed_segment(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    low: float,
    high: float,
) -> tuple[tuple[float, float, float, float], ...] | None:
    """The part of segment `a`-`b` inside the box's z range, or None.

    The segment counterpart of `_trimmed`, likewise using linear interpolation.
    """
    first, last = 0.0, 1.0
    for bound, sign in ((low, 1.0), (high, -1.0)):
        into_a, into_b = sign * (a[2] - bound), sign * (b[2] - bound)
        if into_a < 0.0 and into_b < 0.0:
            return None
        if into_a < 0.0:
            first = max(first, into_a / (into_a - into_b))
        elif into_b < 0.0:
            last = min(last, into_a / (into_a - into_b))
    if last <= first:
        return None

    def between(t: float) -> tuple[float, float, float, float]:
        x, y, z, shade = ((1.0 - t) * p + t * q for p, q in zip(a, b))
        return (x, y, z, shade)

    return between(first), between(last)


def _no_faces() -> np.ndarray:
    return np.empty((0, 3), dtype=np.uint32)


def _lit(upright: np.ndarray) -> np.ndarray:
    """The light each vertex receives, from the grid's slope there.

    The normal of a height field is `(-dz/dx, -dz/dy, 1)` normalized, which can be
    computed directly on the array without a mesh, avoiding face normals that would
    have to account for holes. The light is fixed in the world, so rotating the picture
    moves the highlight.
    """
    step_x = WORLD / max(upright.shape[0] - 1, 1)
    step_y = WORLD / max(upright.shape[1] - 1, 1)
    slope_x = np.nan_to_num(np.gradient(upright, step_x, axis=0), nan=0.0)
    slope_y = np.nan_to_num(np.gradient(upright, step_y, axis=1), nan=0.0)
    slope_x = np.clip(slope_x, -1e6, 1e6)
    slope_y = np.clip(slope_y, -1e6, 1e6)
    facing = (-slope_x * LIGHT[0] - slope_y * LIGHT[1] + LIGHT[2]) / np.sqrt(
        slope_x**2 + slope_y**2 + 1.0
    )
    return AMBIENT + (1.0 - AMBIENT) * np.clip(facing, 0.0, 1.0)


# -- parametric surfaces and space curves ---------------------------------------
#
# Their values are points `[x, y, z]`, arrays with a last axis of three, over a grid of
# two parameters or along one. Points are kept in data coordinates, with a shade as a
# fourth component, until they are placed in the box at the end.


@dataclass(frozen=True)
class Drawing:
    """Everything a window draws of one plot: the triangles of the solid with a shade
    per vertex, and line segments, as consecutive pairs of points, with a shade per
    point. A space curve has only segments.

    For a numeric shape, `parts` and `strands` give the number of the part each vertex
    and each line point belongs to, and `lone` the line points that are on no panel.
    Other plots have one part, and lines on their triangles, if they have any.
    """

    vertexes: np.ndarray
    faces: np.ndarray
    shading: np.ndarray
    points: np.ndarray
    shades: np.ndarray
    parts: np.ndarray | None = None
    strands: np.ndarray | None = None
    lone: np.ndarray | None = None


def drawing(
    kind: PlotKind,
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    box: Box,
    boundary: evaluate.Boundary | None = None,
    zs: np.ndarray | None = None,
) -> Drawing:
    """The geometry of one plot of any 3D kind, placed in `box`.

    For a surface, `xs` and `ys` are the domain's samples and `values` the heights; for
    a parametric surface they are the parameters' samples and the points; for a space
    curve `values` are its points and the rest is unused; for a numeric shape `xs` and
    `values` are the grids and the points of its `evaluate.Figure`; for an implicit
    surface, `xs`, `ys` and `zs` are the samples of the box and `values` those of
    `u - v` (see `carved`). A surface has both triangles and mesh lines, since it is
    drawn with its lines whether it is wire or solid; a space curve is only lines.
    """
    if kind is PlotKind.IMPLICIT_SURFACE:
        assert zs is not None
        return carved(xs, ys, zs, values, box)
    if kind is PlotKind.POINTS:
        return paneled(xs, values, box)
    if kind is PlotKind.SPACE_CURVE:
        points, shades = path(values, box)
        return Drawing(_no_vertexes(), _no_faces(), np.empty(0), points, shades)
    if kind is PlotKind.PARAMETRIC_SURFACE:
        vertexes, faces, shading = patch(xs, ys, values, box, boundary)
        lines = patch_wire(xs, ys, values, box, boundary)
    else:
        vertexes, faces, shading = mesh(xs, ys, values, box, boundary)
        lines = wire(xs, ys, values, box, boundary)
    return Drawing(vertexes, faces, shading, *lines)


#: The brightness of a vertex whose normal is undefined, where the surface folds to a
#: point or a line, as a fraction of the light's range: neither lit nor in shadow.
UNLIT = 0.5


def patch(
    us: np.ndarray,
    vs: np.ndarray,
    values: np.ndarray,
    box: Box,
    boundary: evaluate.Boundary | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A parametric surface's vertices in the box, its faces, and per-vertex shading.

    The counterpart of `mesh` for a grid of points over the parameters `us` and `vs`. A
    cell whose four points are real and inside the box is two triangles. A cell crossed
    by the edge of the parameters' domain is filled from its real corners and the
    crossings in `boundary`, as `mesh` does in the floor (without `boundary` it is
    dropped, leaving a hole a cell wide), and a triangle that leaves the box is clipped
    to it, on whichever of its six walls it crosses.

    The shading mixes the point's height in the box with a light from the surface's
    true normal, as `mesh` does with a height field's (see the module on its sides).
    """
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 3 or points.shape[0] < 2 or points.shape[1] < 2:
        return _no_vertexes(), _no_faces(), np.empty(0)
    finite = np.isfinite(points).all(axis=-1)
    world = _placed(points, box)
    lit = _sheet_lit(world)
    shading = _shaded(points[..., 2], box, lit)
    inside = finite & _within(points, box)
    vertexes = np.where(finite[..., None], world, 0.0).reshape(-1, 3)
    shape = finite.shape
    index = np.arange(finite.size).reshape(shape)
    whole = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
    corners = [
        index[:-1, :-1][whole],
        index[1:, :-1][whole],
        index[1:, 1:][whole],
        index[:-1, 1:][whole],
    ]
    faces = np.concatenate(
        [
            np.stack(corners[:3], axis=1),
            np.stack([corners[0], corners[2], corners[3]], axis=1),
        ]
    )
    some = finite[:-1, :-1] | finite[1:, :-1] | finite[1:, 1:] | finite[:-1, 1:]
    quads = finite[:-1, :-1] & finite[1:, :-1] & finite[1:, 1:] & finite[:-1, 1:]
    cells = some & ~whole & ~_beyond(points, finite, box)
    if boundary is None:
        cells &= quads
    gained: list[tuple[float, float, float, float]] = []
    patches: list[tuple[int, int, int]] = []
    offset = finite.size
    for i, j in zip(*np.nonzero(cells)):
        filled = _cell(
            int(i), int(j), us, vs, points, finite, shading, lit, boundary, box
        )
        for polygon in filled:
            for triangle in _fanned(polygon):
                clipped = _boxed(triangle, box)
                if len(clipped) < 3:
                    continue
                base = offset + len(gained)
                gained.extend(clipped)
                patches.extend(
                    (base, base + k, base + k + 1) for k in range(1, len(clipped) - 1)
                )
    flat = np.nan_to_num(shading, nan=DIM).reshape(-1)
    if gained:
        extra = np.array(gained, dtype=np.float64)
        vertexes = np.concatenate([vertexes, _placed(extra[:, :3], box)])
        flat = np.concatenate([flat, extra[:, 3]])
        patched = np.array(patches, dtype=np.int64)
        faces = np.concatenate([faces, patched]) if faces.size else patched
    return (
        vertexes.astype(np.float32),
        faces.astype(np.uint32) if faces.size else _no_faces(),
        flat,
    )


def patch_wire(
    us: np.ndarray,
    vs: np.ndarray,
    values: np.ndarray,
    box: Box,
    boundary: evaluate.Boundary | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A parametric surface as a wireframe of its parameter lines, with shading.

    The counterpart of `wire`: about `WIRE_LINES` lines along each parameter, at full
    sample resolution, as segments for a `'lines'` item with a shade per point. A
    segment with one end non-real ends at the refined crossing from `boundary`, and is
    dropped without one; every segment is clipped to the box. Hidden lines are removed
    by the window, which draws the solid under them as for any surface.
    """
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 3 or points.shape[0] < 2 or points.shape[1] < 2:
        return _no_lines()
    finite = np.isfinite(points).all(axis=-1)
    lit = _sheet_lit(_placed(points, box))
    shading = _shaded(points[..., 2], box, lit)
    data = np.concatenate([points, shading[..., None]], axis=-1)
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    rows = _drawn(points.shape[0])
    columns = _drawn(points.shape[1])
    # Lines of constant first parameter run along the second, and the other way round.
    for along, picked in ((True, rows), (False, columns)):
        if along:
            first, second = data[picked, :-1], data[picked, 1:]
            here, there = finite[picked, :-1], finite[picked, 1:]
        else:
            first, second = data[:-1, picked], data[1:, picked]
            here, there = finite[:-1, picked], finite[1:, picked]
        both = here & there
        starts.append(first[both])
        ends.append(second[both])
        if boundary is None:
            continue
        for i, j in zip(*np.nonzero(here != there)):
            row, column = (picked[i], j) if along else (i, picked[j])
            crossing = _sheet_crossing(row, column, along, us, vs, lit, boundary, box)
            if crossing is None:
                continue
            kept = (first if here[i, j] else second)[i, j]
            starts.append(kept[None, :])
            ends.append(np.array([crossing]))
    a = np.concatenate(starts) if starts else np.empty((0, 4))
    b = np.concatenate(ends) if ends else np.empty((0, 4))
    return _segments(a, b, box)


def path(values: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray]:
    """A space curve as line segments in the box, with a shade per point.

    Consecutive real points are joined, so a NaN point is a gap, and each segment is
    clipped to the box. A curve has no surface to light, so its shade is its height in
    the box, kept bright enough to read as a line.
    """
    points = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    if len(points) < 2:
        return _no_lines()
    finite = np.isfinite(points).all(axis=1)
    shade = _shaded(points[:, 2], box, np.ones(len(points)))
    data = np.concatenate([points, shade[:, None]], axis=1)
    joined = finite[:-1] & finite[1:]
    return _segments(data[:-1][joined], data[1:][joined], box)


def _segments(
    a: np.ndarray, b: np.ndarray, box: Box
) -> tuple[np.ndarray, np.ndarray]:
    """Segments `a`-`b` (rows of x, y, z and shade in data coordinates) clipped to the
    box, as consecutive pairs of placed points and their shades."""
    if not len(a):
        return _no_lines()
    data = _walled(a, b, box)
    return _placed(data[:, :3], box).astype(np.float32), data[:, 3]


def _walled(a: np.ndarray, b: np.ndarray, box: Box) -> np.ndarray:
    """The parts of the segments `a`-`b` inside the box, as consecutive pairs of rows.

    The rows are x, y and z in data coordinates and any number of further columns.
    Clipped by the parametric line form of each wall (Liang-Barsky), for all segments
    at once, interpolating the other columns with the position.
    """
    first = np.zeros(len(a))
    last = np.ones(len(a))
    kept = np.ones(len(a), dtype=bool)
    with np.errstate(all="ignore"):
        for axis, (low, high) in enumerate((box.x, box.y, box.z)):
            for bound, sign in ((low, 1.0), (high, -1.0)):
                into_a = sign * (a[:, axis] - bound)
                into_b = sign * (b[:, axis] - bound)
                kept &= (into_a >= 0.0) | (into_b >= 0.0)
                at = into_a / (into_a - into_b)
                entering = (into_a < 0.0) & (into_b >= 0.0)
                leaving = (into_b < 0.0) & (into_a >= 0.0)
                first = np.where(entering, np.maximum(first, at), first)
                last = np.where(leaving, np.minimum(last, at), last)
    kept &= last > first
    a, b, first, last = a[kept], b[kept], first[kept, None], last[kept, None]
    start = a + first * (b - a)
    end = a + last * (b - a)
    return np.stack([start, end], axis=1).reshape(-1, a.shape[1])


# -- shapes given as numeric points ---------------------------------------------


def paneled(grids: np.ndarray, values: np.ndarray, box: Box) -> Drawing:
    """The grids of points of a numeric shape (see `evaluate.Figure`), placed in `box`.

    A grid of several rows is a panel for each cell whose corners are all real, and the
    lines of its rows and columns; a single row is a line, and a single point three
    short strokes crossing at it. All of them are clipped to the box, which only cuts a
    shape where it was typed.

    Shapes of hundreds of panels usually have only a few sizes of grid among them, so
    the grids of each size are made together.
    """
    grids = np.asarray(grids, dtype=np.int64).reshape(-1, 3)
    points = _snapped(np.asarray(values, dtype=np.float64).reshape(-1, 3), box)
    counts = grids[:, 0] * grids[:, 1]
    starts = np.cumsum(counts) - counts
    panels: list[np.ndarray] = []
    starting: list[np.ndarray] = []
    ending: list[np.ndarray] = []
    marked: list[np.ndarray] = []
    for rows, columns in np.unique(grids[:, :2], axis=0):
        one = np.flatnonzero((grids[:, 0] == rows) & (grids[:, 1] == columns))
        at = starts[one, None] + np.arange(rows * columns)
        sheets = points[at].reshape(len(one), rows, columns, 3)
        parts = grids[one, 2].astype(np.float64)
        if rows == columns == 1:
            marked.append(np.column_stack([sheets[:, 0, 0], parts]))
            continue
        light = None
        if rows > 1 and columns > 1:
            found, light = _panels(sheets, parts, box)
            panels.append(found)
        for first, second in _strands(sheets, parts, light, box):
            starting.append(first)
            ending.append(second)
    vertexes, faces, shading, held = _cornered(panels, box)
    lines = _walled(
        np.concatenate([np.empty((0, 6)), *starting]),
        np.concatenate([np.empty((0, 6)), *ending]),
        box,
    )
    marks = np.concatenate([np.empty((0, 4)), *marked])
    marks = marks[_within(marks[:, :3], box)]
    strokes = _placed(marks[:, :3], box)[:, None, :] + MARK * np.concatenate(
        [np.stack([-arm, arm]) for arm in np.eye(3)]
    )
    ends = strokes.shape[1]
    bright = _shaded(marks[:, 2], box, np.ones(len(marks)))
    return Drawing(
        vertexes,
        faces,
        shading,
        np.concatenate([_placed(lines[:, :3], box), strokes.reshape(-1, 3)]).astype(
            np.float32
        ),
        np.concatenate([lines[:, 3], np.repeat(bright, ends)]),
        held,
        np.concatenate([lines[:, 4], np.repeat(marks[:, 3], ends)]).astype(np.int64),
        np.concatenate([lines[:, 5] > 0.5, np.ones(len(marks) * ends, dtype=bool)]),
    )


def _snapped(points: np.ndarray, box: Box) -> np.ndarray:
    """Points with the coordinates that are on a wall of the box up to rounding put
    exactly on it. A shape reaches the walls of the box it sizes, whose ends are
    rounded, and an edge or a panel along a wall must not be cut off there."""
    points = points.copy()
    for axis, (low, high) in enumerate(box.spans):
        for wall in (low, high):
            with np.errstate(invalid="ignore"):
                near = np.abs(points[:, axis] - wall) <= 1e-9 * (high - low)
            points[near, axis] = wall
    return points


def _panels(
    sheets: np.ndarray, parts: np.ndarray, box: Box
) -> tuple[np.ndarray, np.ndarray]:
    """The panels of equally large grids: the four corners of each in order around it,
    as rows of x, y, z, shade and part, and the light of every cell, NaN where there is
    no panel.

    A panel is lit by the normal of its plane, the cross product of its diagonals, which
    is defined where two corners meet, as in a triangle given as two rows. One with no
    area is left out, and so is one with a corner that isn't real.
    """
    corners = np.stack(
        [
            sheets[:, :-1, :-1],
            sheets[:, 1:, :-1],
            sheets[:, 1:, 1:],
            sheets[:, :-1, 1:],
        ],
        axis=3,
    )
    world = _placed(corners, box)
    normals = np.cross(
        world[..., 2, :] - world[..., 0, :], world[..., 3, :] - world[..., 1, :]
    )
    size = np.abs(world - world[..., :1, :]).max(axis=(-1, -2))
    with np.errstate(invalid="ignore"):
        flat = ~(np.linalg.norm(normals, axis=-1) > 1e-9 * size**2)
    light = np.where(flat, np.nan, _normal_lit(normals))
    kept = ~flat
    chosen = corners[kept]
    shade = _shaded(chosen[..., 2], box, light[kept][:, None])
    part = np.broadcast_to(parts[:, None, None], kept.shape)[kept]
    rest = np.stack([shade, np.broadcast_to(part[:, None], shade.shape)], axis=-1)
    return np.concatenate([chosen, rest], axis=-1), light


def _strands(
    sheets: np.ndarray, parts: np.ndarray, light: np.ndarray | None, box: Box
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The lines along the rows and the columns of equally large grids, as segments from
    the rows of one array to those of the other: x, y, z, shade, part, and 1 for a line
    by itself.

    A line on panels has the light of those on either side of it, or neither light nor
    shadow where they have no area, and one by itself, as a space curve, is fully lit.
    It is by itself if its grid has no panels. Segments of no length are left out, such
    as those of a row that is one point.
    """
    middling = AMBIENT + (1.0 - AMBIENT) * UNLIT
    found = []
    for across in (False, True):
        if across:
            sheets = sheets.swapaxes(1, 2)
            light = None if light is None else light.swapaxes(1, 2)
        a, b = sheets[:, :, :-1], sheets[:, :, 1:]
        lone = np.ones(a.shape[:-1], dtype=bool)
        lit = np.ones(a.shape[:-1])
        if light is not None:
            lone[np.isfinite(light).any(axis=(1, 2))] = False
            lit[~lone] = middling
            sides = np.full((2, *a.shape[:-1]), np.nan)
            sides[0, :, 1:] = light
            sides[1, :, :-1] = light
            beside = np.isfinite(sides).any(axis=0)
            lit[beside] = np.nanmean(sides[:, beside], axis=0)
        kept = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1)
        kept &= (a != b).any(axis=-1)
        part = np.broadcast_to(parts[:, None, None], kept.shape)[kept]
        ends = [
            np.column_stack(
                [
                    end[kept],
                    _shaded(end[kept][:, 2], box, lit[kept]),
                    part,
                    lone[kept],
                ]
            )
            for end in (a, b)
        ]
        found.append((ends[0], ends[1]))
    return found


def _cornered(
    panels: list[np.ndarray], box: Box
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Panels as vertices placed in the box, triangles, and a shade and a part number
    per vertex. No two panels share a vertex, so each keeps its own light and color."""
    corners = np.concatenate([np.empty((0, 4, 5)), *panels])
    inside = _within(corners[..., :3], box).all(axis=1)
    cut = corners[~inside]
    corners = corners[inside]
    index = 4 * np.arange(len(corners))[:, None]
    rows = [corners.reshape(-1, 5)]
    faces = [index + (0, 1, 2), index + (0, 2, 3)]
    base = 4 * len(corners)
    for panel in cut:
        part = panel[0, 4]
        corner = [tuple(float(value) for value in one[:4]) for one in panel]
        for triangle in _fanned(corner):
            clipped = _boxed(triangle, box)
            if len(clipped) < 3:
                continue
            rows.append(np.array([(*point, part) for point in clipped]))
            fan = range(1, len(clipped) - 1)
            faces.append(np.array([(base, base + k, base + k + 1) for k in fan]))
            base += len(clipped)
    held = np.concatenate(rows)
    return (
        _placed(held[:, :3], box).astype(np.float32),
        np.concatenate(faces).astype(np.uint32),
        held[:, 3],
        held[:, 4].astype(np.int64),
    )


def _no_vertexes() -> np.ndarray:
    return np.empty((0, 3), dtype=np.float32)


def _no_lines() -> tuple[np.ndarray, np.ndarray]:
    return np.empty((0, 3), dtype=np.float32), np.empty(0)


def _placed(points: np.ndarray, box: Box) -> np.ndarray:
    """Points in data coordinates, placed in the box's world coordinates."""
    return np.stack(
        [box.across(points[..., 0]), box.along(points[..., 1]), box.up(points[..., 2])],
        axis=-1,
    )


def _within(points: np.ndarray, box: Box) -> np.ndarray:
    """Which points lie inside the box, walls included."""
    inside = np.ones(points.shape[:-1], dtype=bool)
    with np.errstate(invalid="ignore"):
        for axis, (low, high) in enumerate((box.x, box.y, box.z)):
            inside &= (points[..., axis] >= low) & (points[..., axis] <= high)
    return inside


def _beyond(points: np.ndarray, finite: np.ndarray, box: Box) -> np.ndarray:
    """Which cells have all four corners real and past one wall of the box, so that
    nothing of them is drawn."""
    gone = np.zeros((points.shape[0] - 1, points.shape[1] - 1), dtype=bool)
    quads = finite[:-1, :-1] & finite[1:, :-1] & finite[1:, 1:] & finite[:-1, 1:]
    with np.errstate(invalid="ignore"):
        for axis, (low, high) in enumerate((box.x, box.y, box.z)):
            for past in (points[..., axis] < low, points[..., axis] > high):
                gone |= past[:-1, :-1] & past[1:, :-1] & past[1:, 1:] & past[:-1, 1:]
    return gone & quads


def _shaded(heights: np.ndarray, box: Box, lit: np.ndarray) -> np.ndarray:
    """A shade per point from its height in the box and the light it gets, mixed as
    `mesh` mixes them."""
    low, high = box.z
    with np.errstate(invalid="ignore"):
        ramp = np.clip((heights - low) / (high - low), 0.0, 1.0)
    return HEIGHT_SHARE * (DIM + (1.0 - DIM) * ramp) + (1.0 - HEIGHT_SHARE) * lit


def _sheet_lit(world: np.ndarray) -> np.ndarray:
    """The light each point of a parametric surface gets, from its true normal.

    A face's normal is the cross product of its cell's diagonals, which stays defined
    where two corners meet, as at a sphere's pole, and a point's normal is the sum of
    those of the faces around it, so the faces beside a hole still give it one. The
    light is the same on either side (see the module), so the normal's direction along
    its line doesn't matter. In world coordinates, since that is the shape seen.

    The faces around a point need not agree on a side, though: where a parametrization
    folds back, as a sphere over a full turn of both angles does at its poles, or
    crosses itself, as a Klein bottle does along its seam, neighboring faces turn their
    normals opposite ways, and summed as they are they would cancel. So each face's
    normal is first turned to the side of the largest of them.
    """
    rising = world[1:, 1:] - world[:-1, :-1]
    falling = world[:-1, 1:] - world[1:, :-1]
    faces = np.nan_to_num(np.cross(rising, falling), nan=0.0, posinf=0.0, neginf=0.0)
    nu, nv = world.shape[:2]
    # The four faces around each point, zero where a point has fewer.
    around = np.zeros((4, nu, nv, 3))
    around[0, :-1, :-1] = faces
    around[1, 1:, :-1] = faces
    around[2, :-1, 1:] = faces
    around[3, 1:, 1:] = faces
    sizes = np.linalg.norm(around, axis=-1)
    largest = np.take_along_axis(
        around, np.argmax(sizes, axis=0)[None, ..., None], axis=0
    )[0]
    sides = np.where(np.einsum("kijc,ijc->kij", around, largest) < 0.0, -1.0, 1.0)
    normals = (around * sides[..., None]).sum(axis=0)
    length = np.linalg.norm(normals, axis=-1)
    light = np.asarray(LIGHT, dtype=np.float64)
    light = light / np.linalg.norm(light)
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = np.abs(normals @ light) / length
    facing = np.where(length > 0.0, facing, UNLIT)
    facing = np.clip(np.nan_to_num(facing, nan=UNLIT), 0.0, 1.0)
    return AMBIENT + (1.0 - AMBIENT) * facing


def _sheet_crossing(
    i: int,
    j: int,
    along: bool,
    us: np.ndarray,
    vs: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary,
    box: Box,
) -> tuple[float, float, float, float] | None:
    """The refined point where a parametric surface stops being real, on the grid edge
    from point `(i, j)` to the next along the second parameter (`along`) or the first,
    with its shade, or None if the edge has no crossing.

    The light is interpolated between the edge's ends, as `_crossing` does.
    """
    if along:
        at, point = float(boundary.along[i, j]), boundary.along_z[i, j]
        ends = (float(lit[i, j]), float(lit[i, j + 1]))
        low, high = float(vs[j]), float(vs[j + 1])
    else:
        at, point = float(boundary.across[i, j]), boundary.across_z[i, j]
        ends = (float(lit[i, j]), float(lit[i + 1, j]))
        low, high = float(us[i]), float(us[i + 1])
    if not np.isfinite(at) or not np.isfinite(point).all():
        return None
    t = min(max((at - low) / (high - low), 0.0), 1.0) if high != low else 0.5
    light = (1.0 - t) * ends[0] + t * ends[1]
    shade = float(_shaded(np.array([point[2]]), box, np.array([light]))[0])
    return (float(point[0]), float(point[1]), float(point[2]), shade)


def _cell(
    i: int,
    j: int,
    us: np.ndarray,
    vs: np.ndarray,
    points: np.ndarray,
    finite: np.ndarray,
    shading: np.ndarray,
    lit: np.ndarray,
    boundary: evaluate.Boundary | None,
    box: Box,
) -> list[list[tuple[float, float, float, float]]]:
    """The marching-squares fill of a partial cell of a parametric surface.

    As `_filled` does in the floor: the real corners in perimeter order, with the
    refined crossing on each edge that straddles the domain's edge; the ambiguous case
    becomes two triangles; an edge with no crossing leaves the cell unfilled. The
    polygon is convex in the parameters, so it fans into triangles there.
    """
    kept = [bool(finite[i + di, j + dj]) for di, dj in CELL]
    corner = [
        (
            float(points[i + di, j + dj, 0]),
            float(points[i + di, j + dj, 1]),
            float(points[i + di, j + dj, 2]),
            float(shading[i + di, j + dj]),
        )
        for di, dj in CELL
    ]
    crossing: list[tuple[float, float, float, float] | None] = [None] * 4
    for k in range(4):
        if kept[k] == kept[(k + 1) % 4]:
            continue
        if boundary is None:
            return []
        # Edge k runs from corner k to k+1: along the first parameter for k = 0 and 2,
        # along the second for k = 1 and 3.
        if k == 0:
            found = _sheet_crossing(i, j, False, us, vs, lit, boundary, box)
        elif k == 1:
            found = _sheet_crossing(i + 1, j, True, us, vs, lit, boundary, box)
        elif k == 2:
            found = _sheet_crossing(i, j + 1, False, us, vs, lit, boundary, box)
        else:
            found = _sheet_crossing(i, j, True, us, vs, lit, boundary, box)
        if found is None:
            return []
        crossing[k] = found
    if sum(kept) == 2 and kept[0] == kept[2]:
        first = 0 if kept[0] else 1
        return [
            [crossing[(c + 3) % 4], corner[c], crossing[c]]  # type: ignore[list-item]
            for c in (first, first + 2)
        ]
    polygon: list[tuple[float, float, float, float]] = []
    for k in range(4):
        if kept[k]:
            polygon.append(corner[k])
        if crossing[k] is not None:
            polygon.append(crossing[k])  # type: ignore[arg-type]
    return [polygon] if len(polygon) >= 3 else []


def _fanned(
    polygon: list[tuple[float, float, float, float]],
) -> list[list[tuple[float, float, float, float]]]:
    """A polygon as a fan of triangles from its first vertex."""
    return [
        [polygon[0], polygon[k], polygon[k + 1]] for k in range(1, len(polygon) - 1)
    ]


def _boxed(
    polygon: list[tuple[float, float, float, float]], box: Box
) -> list[tuple[float, float, float, float]]:
    """A flat convex polygon (here a triangle) clipped to the box, wall by wall.

    `_trimmed` does this for z alone; a parametric surface can leave the box through
    any wall. The result is still flat and convex, so a fan can triangulate it.
    """
    for axis, (low, high) in enumerate((box.x, box.y, box.z)):
        for bound, sign in ((low, 1.0), (high, -1.0)):
            kept: list[tuple[float, float, float, float]] = []
            for at, point in enumerate(polygon):
                previous = polygon[at - 1]
                in_point = sign * (point[axis] - bound) >= 0.0
                in_previous = sign * (previous[axis] - bound) >= 0.0
                if in_point != in_previous:
                    t = (bound - previous[axis]) / (point[axis] - previous[axis])
                    x, y, z, shade = (
                        (1.0 - t) * p + t * q for p, q in zip(previous, point)
                    )
                    kept.append((x, y, z, shade))
                if in_point:
                    kept.append(point)
            polygon = kept
            if len(polygon) < 3:
                return []
    return polygon


# -- implicit surfaces ----------------------------------------------------------
#
# The zero level of `u - v` sampled over the box, a grid of values with an axis per
# axis of the box. Marching cubes cuts each cube of eight samples whose signs differ,
# where the values cross zero along its edges; a cube with a sample that is not real is
# skipped, so the surface ends ragged there, a cube wide of where it stops being real.

#: The corners of a cube of the grid, by number: bit `a` of a corner's number is its
#: step along axis `a`.
CUBE = tuple((corner & 1, corner >> 1 & 1, corner >> 2 & 1) for corner in range(8))

#: The twelve edges of a cube, each as its axis and the corner it starts from, the one
#: with the lower step along that axis.
CUBE_EDGES = tuple(
    (axis, corner) for axis in range(3) for corner in range(8) if not corner >> axis & 1
)


def _cube_table() -> np.ndarray:
    """The triangles of each of the 256 sign patterns of a cube's corners, as the cube
    edges their corners lie on, padded with -1.

    Built from the faces rather than written out: on each face, the crossings are
    joined as `contour.CASES` joins them in a cell, the two ambiguous patterns cutting
    off the negative corners. Neighboring cubes see a shared face's four corners alike,
    so they cut it alike and the surface has no cracks; and the mesh lines, which are
    contours of slices made of those faces, lie along the triangles' edges. The
    segments on a cube's six faces close into loops, since each crossed edge is on two
    faces, and each loop is fanned into triangles.
    """
    edge_of = {
        frozenset((corner, corner | 1 << axis)): at
        for at, (axis, corner) in enumerate(CUBE_EDGES)
    }
    faces = []
    for axis in range(3):
        first, second = (other for other in range(3) if other != axis)
        for side in (0, 1):
            faces.append(
                [
                    side << axis | step << first | rise << second
                    for step, rise in ((0, 0), (1, 0), (1, 1), (0, 1))
                ]
            )
    tables: list[list[tuple[int, int, int]]] = []
    for signs in range(256):
        joined: dict[int, list[int]] = {}
        for corners in faces:
            pattern = sum(
                1 << k for k, corner in enumerate(corners) if signs >> corner & 1
            )
            for one, other in contour.CASES.get(pattern, ()):
                ends = [
                    edge_of[frozenset((corners[k], corners[(k + 1) % 4]))]
                    for k in (one, other)
                ]
                joined.setdefault(ends[0], []).append(ends[1])
                joined.setdefault(ends[1], []).append(ends[0])
        triangles: list[tuple[int, int, int]] = []
        left = set(joined)
        while left:
            loop = [min(left)]
            left.discard(loop[0])
            while True:
                after = [edge for edge in joined[loop[-1]] if edge in left]
                if not after:
                    break
                loop.append(after[0])
                left.discard(after[0])
            triangles.extend(
                (loop[0], loop[k], loop[k + 1]) for k in range(1, len(loop) - 1)
            )
        tables.append(triangles)
    widest = max(len(triangles) for triangles in tables)
    table = np.full((256, widest, 3), -1, dtype=np.int8)
    for signs, triangles in enumerate(tables):
        if triangles:
            table[signs, : len(triangles)] = triangles
    return table


_CUBES: tuple[np.ndarray, np.ndarray] | None = None


def _cubes() -> tuple[np.ndarray, np.ndarray]:
    """The table of `_cube_table`, built on first use, and the number of triangles of
    each pattern."""
    global _CUBES
    if _CUBES is None:
        table = _cube_table()
        _CUBES = table, (table[..., 0] >= 0).sum(axis=1)
    return _CUBES


def _signs(
    field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Which samples are real and which positive, which cubes are real at all eight
    corners, each cube's sign pattern (bit k for corner k positive), and which real
    cubes the zero level cuts."""
    finite = np.isfinite(field)
    with np.errstate(invalid="ignore"):
        positive = field > 0.0
    whole = _all_corners(finite)
    signs = np.zeros(whole.shape, dtype=np.uint8)
    for corner, (di, dj, dk) in enumerate(CUBE):
        signs |= _shifted(positive, di, dj, dk).astype(np.uint8) << corner
    cut = whole & (signs != 0) & (signs != 255)
    return finite, positive, whole, signs, cut


def triangles(values: np.ndarray) -> int:
    """How many triangles marching cubes makes of an implicit surface's grid, at most:
    `carved` drops those of no area. Counted from the cubes' sign patterns alone, so
    it is cheap next to building them."""
    field = np.asarray(values, dtype=np.float64)
    if field.ndim != 3 or min(field.shape) < 2:
        return 0
    *_, signs, cut = _signs(field)
    return int(_cubes()[1][signs[cut]].sum())


def reach(f: Any, start: Spans, count: int) -> Reach:
    """Where the implicit surface `f = 0` lies: its span on each axis where one can be
    found, for View all to fit the box to. `f` is evaluated `count` to a side on each
    of a few boxes, the first of them `start`.

    The surface is in the cubes of the grid with a corner where `f` is negative and
    one where it isn't, which may reach the walls of the box; sides that meet without
    crossing, as in `x^2 + y^2 + z^2 = 0`, make no surface. Where it reaches none of
    the walls, its span is the bounding box of those cubes, and the search ends: a
    sphere is found whole, however small or large next to `start`. Otherwise the box
    is doubled about its center on each axis whose walls the surface reaches, or on
    every axis where no surface was found, at most `REACH_DOUBLINGS` times. An axis
    that isn't doubled keeps its samples, so the surface's span on it is measured as
    finely from one box to the next.

    If the surface still reaches a wall, an axis has a span only if the surface
    reaches neither of its walls and its span grew by no more than a cube at the last
    doubling. So a cylinder has one across its axis and none along it, and a plane,
    cone or paraboloid has none on an axis it runs along; a paraboloid's span across
    its axis grows as the box doubles along it, and reaches the walls in turn. Where no
    surface was found at all, there is no span on any axis.

    The spans found are refined by one more sampling (see `_refined`), since a coarse
    grid misses what of the surface lies between its samples, such as the caps of a
    sphere. In all, at most `REACH_DOUBLINGS + 2` grids are sampled. Nothing is decided
    about the equation: a surface thinner than the grid can be missed.
    """
    box = [(float(low), float(high)) for low, high in start]
    before: list[tuple[float, float]] | None = None
    found: list[tuple[float, float]] | None = None
    walled = [True, True, True]
    for doubling in range(REACH_DOUBLINGS + 1):
        if doubling:
            before = found
            box = [
                (low - (high - low) / 2, high + (high - low) / 2) if wall else (low, high)
                for (low, high), wall in zip(box, walled, strict=True)
            ]
        measured = _measured(f, box, count)
        if measured is None:
            found, walled = None, [True, True, True]
            continue
        found, walled = measured
        if not any(walled):
            return _refined(f, box, found, [True, True, True], count)
    if found is None:
        return UNREACHED
    bounded = []
    for axis, ((low, high), wall) in enumerate(zip(found, walled, strict=True)):
        cube = (box[axis][1] - box[axis][0]) / (count - 1)
        grew = before is None or (
            low < before[axis][0] - cube or high > before[axis][1] + cube
        )
        bounded.append(not wall and not grew)
    return _refined(f, box, found, bounded, count)


def _measured(
    f: Any, box: list[tuple[float, float]], count: int
) -> tuple[list[tuple[float, float]], list[bool]] | None:
    """The bounding box of the cubes the zero level of `f` crosses, sampled `count` to
    a side over `box`, and on each axis whether they reach a wall; None if it crosses
    none. Each grid has the time limit a sampling has (see `evaluate.budgeted`)."""
    evaluate.budgeted(f)
    *axes, values = evaluate.volume_eval(f, *box, count)
    cut = _crossed(np.asarray(values, dtype=np.float64))
    if not cut.any():
        return None
    found, walled = [], []
    for axis, samples in enumerate(axes):
        others = tuple(other for other in range(3) if other != axis)
        cells = np.flatnonzero(cut.any(axis=others))
        first, last = int(cells[0]), int(cells[-1])
        found.append((float(samples[first]), float(samples[last + 1])))
        walled.append(first == 0 or last == len(samples) - 2)
    return found, walled


def _refined(
    f: Any,
    box: list[tuple[float, float]],
    found: list[tuple[float, float]],
    bounded: list[bool],
    count: int,
) -> Reach:
    """The spans `found` in `box` on the `bounded` axes, measured more finely.

    What of a smooth surface lies between the samples reaches less than a cube beyond
    the cubes it crosses. So the box is narrowed on those axes to their spans and a
    cube more on each side, sampled again, which makes the cubes finer, and each span
    is what is found there and a finer cube more, within the narrowed box.
    """
    if not any(bounded):
        return UNREACHED
    narrowed = []
    for (low, high), (lowest, highest), fits in zip(box, found, bounded, strict=True):
        cube = (high - low) / (count - 1)
        narrowed.append((lowest - cube, highest + cube) if fits else (low, high))
    measured = _measured(f, narrowed, count)
    spans: list[Span | None] = []
    for axis, ((low, high), fits) in enumerate(zip(narrowed, bounded, strict=True)):
        if not fits:
            spans.append(None)
            continue
        if measured is not None and not measured[1][axis]:
            cube = (high - low) / (count - 1)
            lowest, highest = measured[0][axis]
            low, high = max(low, lowest - cube), min(high, highest + cube)
        spans.append(Span(low, high, low, high))
    return spans[0], spans[1], spans[2]


def _crossed(field: np.ndarray) -> np.ndarray:
    """Which cubes of the grid the zero level crosses: those real at all eight corners,
    with a corner below zero and one that isn't."""
    finite = np.isfinite(field)
    with np.errstate(invalid="ignore"):
        below = field < 0.0
    return _all_corners(finite) & ~_all_corners(below) & ~_all_corners(~below)


def carved(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    values: np.ndarray,
    box: Box,
) -> Drawing:
    """An implicit surface, the zero level of `values` over the samples `xs`, `ys` and
    `zs`, placed in `box`: its triangles with a shade per vertex, and its mesh lines.

    Only the cubes where the sign changes are visited. A vertex is where an edge of the
    grid crosses zero, by linear interpolation, and is shared by the triangles of the
    cubes around that edge. Its light comes from the gradient of the grid, its normal,
    interpolated along the edge, and is the same on either side, as a parametric
    surface's is (see the module); it is mixed with its height as for every surface.

    The mesh lines are the surface's sections by about `WIRE_LINES` evenly spaced
    planes of the grid on each axis, the zero contours of those slices, with ends on
    the same vertices. A segment is kept where a cube beside it is drawn.
    """
    field = np.asarray(values, dtype=np.float64)
    if field.ndim != 3 or min(field.shape) < 2:
        return Drawing(_no_vertexes(), _no_faces(), np.empty(0), *_no_lines())
    axes = [np.asarray(one, dtype=np.float64) for one in (xs, ys, zs)]
    finite, positive, whole, signs, cut = _signs(field)
    # The vertices: one on each edge of the grid whose ends are real and differ in
    # sign, numbered axis by axis.
    numbers: list[np.ndarray] = []
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    world = (box.across(axes[0]), box.along(axes[1]), box.up(axes[2]))
    counted = 0
    for axis in range(3):
        low = tuple(slice(0, -1) if one == axis else slice(None) for one in range(3))
        high = tuple(slice(1, None) if one == axis else slice(None) for one in range(3))
        crossing = (finite[low] & finite[high]) & (positive[low] != positive[high])
        number = np.full(crossing.shape, -1, dtype=np.int32)
        at = np.nonzero(crossing)
        number[at] = np.arange(counted, counted + at[0].size)
        counted += at[0].size
        numbers.append(number)
        start, end = field[low][at], field[high][at]
        share = start / (start - end)
        point = np.stack([axes[one][at[one]] for one in range(3)], axis=1)
        point[:, axis] += share * (axes[axis][at[axis] + 1] - axes[axis][at[axis]])
        points.append(point)
        beyond = list(at)
        beyond[axis] = at[axis] + 1
        slopes = (
            _gradient(field, world, at),
            _gradient(field, world, tuple(beyond)),
        )
        normals.append(slopes[0] + share[:, None] * (slopes[1] - slopes[0]))
    if not counted:
        return Drawing(_no_vertexes(), _no_faces(), np.empty(0), *_no_lines())
    located = np.concatenate(points)
    lit = _normal_lit(np.concatenate(normals))
    shading = _shaded(located[:, 2], box, lit)
    ci, cj, ck = np.nonzero(cut)
    del cut, positive, finite
    around = np.stack(
        [
            numbers[axis][ci + di, cj + dj, ck + dk]
            for axis, corner in CUBE_EDGES
            for di, dj, dk in (CUBE[corner],)
        ],
        axis=1,
    )
    patterns = signs[ci, cj, ck]
    del ci, cj, ck
    # One row per triangle: its cube and its place in the cube's list.
    table, counts = _cubes()
    many = counts[patterns]
    cube = np.repeat(np.arange(len(patterns)), many)
    place = np.arange(len(cube)) - np.repeat(np.cumsum(many) - many, many)
    faces = around[cube[:, None], table[patterns[cube], place]]
    del around, cube, place
    placed = _placed(located, box)
    faces = faces[_spread(placed, faces)]
    vertexes = placed.astype(np.float32)
    used = np.zeros(len(located), dtype=bool)
    used[faces.ravel()] = True
    lines = _sections(field, numbers, whole)
    lines = lines[used[lines].all(axis=1) & (lines[:, 0] != lines[:, 1])]
    lines = lines[(placed[lines[:, 0]] != placed[lines[:, 1]]).any(axis=1)]
    return Drawing(
        vertexes,
        faces.astype(np.uint32) if faces.size else _no_faces(),
        shading,
        vertexes[lines.ravel()] if lines.size else _no_vertexes(),
        shading[lines.ravel()] if lines.size else np.empty(0),
    )


def _spread(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which triangles have an area. A vertex on a sample that is exactly zero is
    shared by the edges meeting there, so where the two sides touch without crossing,
    as at a cone's tip, or along `(x + y + z)^2 = 0`, marching cubes makes triangles
    with two or three corners at one point, which would only be drawn as specks."""
    if not len(faces):
        return np.zeros(0, dtype=bool)
    corners = points[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.abs(corners - corners[:, :1]).max(axis=(1, 2))
    return np.linalg.norm(normal, axis=1) > 1e-9 * size**2


#: The most triangles of an implicit surface (see `resample`): a mesh at most this
#: large, with its vertices and lines, fits the memory of the browser's worker.
MOST_TRIANGLES = 500_000


def _shifted(array: np.ndarray, di: int, dj: int, dk: int) -> np.ndarray:
    """The samples at one corner of every cube of the grid, the cube from `[i, j, k]`
    taking the one at `[i + di, j + dj, k + dk]`."""
    return array[
        di : array.shape[0] - 1 + di,
        dj : array.shape[1] - 1 + dj,
        dk : array.shape[2] - 1 + dk,
    ]


def _all_corners(flags: np.ndarray) -> np.ndarray:
    """Which cubes of the grid have all eight corners flagged."""
    every = np.ones(tuple(size - 1 for size in flags.shape), dtype=bool)
    for di, dj, dk in CUBE:
        every &= _shifted(flags, di, dj, dk)
    return every


def _gradient(
    field: np.ndarray, world: tuple[np.ndarray, ...], at: tuple[np.ndarray, ...]
) -> np.ndarray:
    """The gradient of the grid at the samples `at`, in world coordinates, by central
    differences inside the grid and one-sided ones at its walls. NaN where a sample it
    needs is not real."""
    slopes = []
    for axis in range(3):
        size = field.shape[axis]
        before = list(at)
        after = list(at)
        before[axis] = np.maximum(at[axis] - 1, 0)
        after[axis] = np.minimum(at[axis] + 1, size - 1)
        run = world[axis][after[axis]] - world[axis][before[axis]]
        with np.errstate(all="ignore"):
            slopes.append((field[tuple(after)] - field[tuple(before)]) / run)
    return np.stack(slopes, axis=1)


def _normal_lit(normals: np.ndarray) -> np.ndarray:
    """The light of points with these normals, the same on either side (see the
    module), and `UNLIT` where a normal is unknown or zero."""
    normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    length = np.linalg.norm(normals, axis=-1)
    light = np.asarray(LIGHT, dtype=np.float64)
    light = light / np.linalg.norm(light)
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = np.abs(normals @ light) / length
    facing = np.where(length > 0.0, facing, UNLIT)
    facing = np.clip(np.nan_to_num(facing, nan=UNLIT), 0.0, 1.0)
    return AMBIENT + (1.0 - AMBIENT) * facing


def _sections(
    field: np.ndarray, numbers: list[np.ndarray], whole: np.ndarray
) -> np.ndarray:
    """An implicit surface's mesh lines, as pairs of its vertex numbers.

    Each is a zero contour of a slice of the grid, found by `contour.crossed`, on about
    `WIRE_LINES` slices across each axis. A slice across one axis is a grid over the
    other two, in their order, so a cell edge of the slice is an edge of the grid along
    one of them, and its crossing is the vertex `numbers` gives that edge. A segment is
    kept where one of the two cubes on either side of its cell is real at all eight
    corners, and so drawn.
    """
    pairs: list[np.ndarray] = []
    for axis in range(3):
        first, second = (other for other in range(3) if other != axis)
        for at in _drawn(field.shape[axis]):
            i, j, one, other = contour.crossed(np.take(field, at, axis=axis))
            if not i.size:
                continue
            beside = np.zeros(i.shape, dtype=bool)
            for cube in (at - 1, at):
                if 0 <= cube < whole.shape[axis]:
                    beside |= np.take(whole, cube, axis=axis)[i, j]
            i, j, one, other = i[beside], j[beside], one[beside], other[beside]
            ends = [
                _edge_number(numbers, axis, at, first, second, i, j, edge)
                for edge in (one, other)
            ]
            pairs.append(np.stack(ends, axis=1))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    found = np.concatenate(pairs)
    return found[(found >= 0).all(axis=1)]


def _edge_number(
    numbers: list[np.ndarray],
    axis: int,
    at: int,
    first: int,
    second: int,
    i: np.ndarray,
    j: np.ndarray,
    edge: np.ndarray,
) -> np.ndarray:
    """The vertex numbers of the edges `edge` (as `contour` numbers a cell's edges) of
    the cells `i`, `j` of the slice at `at` across `axis`, whose cells step along
    `first` and `second`."""
    found = np.full(i.shape, -1, dtype=np.int64)
    for side in (contour.BOTTOM, contour.RIGHT, contour.TOP, contour.LEFT):
        here = edge == side
        if not here.any():
            continue
        along = first if side in (contour.BOTTOM, contour.TOP) else second
        step = i[here] + (side == contour.RIGHT)
        rise = j[here] + (side == contour.TOP)
        index: list[Any] = [None, None, None]
        index[axis] = at
        index[first] = step
        index[second] = rise
        found[here] = numbers[along][tuple(index)]
    return found


def floored(camera: Sequence[float]) -> tuple[float, float]:
    """The floor edges that carry the x and y axes: the sign of the y of the edge
    along x, and of the x of the edge along y.

    Seen from above the floor, these are the two edges nearest the camera, at the
    bottom of the picture and on the box's outline. Seen from below, those two meet at
    the corner nearest the camera, which is in the middle of the picture with the box
    all round it, so the edges on the outline there are the two farthest from the
    camera, again at the bottom of the picture.
    """
    near_x = -1.0 if float(camera[0]) < 0 else 1.0
    near_y = -1.0 if float(camera[1]) < 0 else 1.0
    if float(camera[2]) < -HALF:
        return -near_y, -near_x
    return near_y, near_x


#: The four upright edges of the box, by the signs of their x and y.
CORNERS = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))


def upright(
    camera: Sequence[float],
    target: Sequence[float],
    held: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """The upright edge of the box that carries the z axis: the left one of the two on
    its outline as the camera sees it, as the signs of its x and y.

    An edge on the outline has nothing of the box in front of it, so a shape standing
    in the box can't cover its numbers, which ignore depth. Of the two, the left is
    where most plotters put a vertical scale.

    An edge's place across the picture is its bearing from the camera: how far it
    stands to the side of the line of sight, over how far ahead. That is what the
    perspective projection does with it, so the edge with the least bearing is the
    leftmost. From a camera over the box's floor, looking steeply down, some edges are
    behind the camera's horizontal position and bearings mean nothing, so the edges
    are compared by how far to the side they stand alone. Looking straight down, the
    z axis points at the camera and has no numbers anyway, and `held` is kept.

    `held` is the edge chosen last. It is kept unless another stands farther left by
    more than `UPRIGHT_SLACK`, so the numbers don't flicker between two edges while
    the camera turns through the line where they change places. Both backends choose
    by this rule: the page, which moves its camera without asking Python, follows it
    step for step in its own `_upright`.
    """
    ahead_x = float(target[0]) - float(camera[0])
    ahead_y = float(target[1]) - float(camera[1])
    length = float(np.hypot(ahead_x, ahead_y))
    if length < 1e-9:
        return held if held is not None else CORNERS[0]
    ahead_x, ahead_y = ahead_x / length, ahead_y / length
    # To the right of the line of sight, seen with z up.
    right_x, right_y = ahead_y, -ahead_x
    spots = []
    for sign_x, sign_y in CORNERS:
        away_x = sign_x * HALF - float(camera[0])
        away_y = sign_y * HALF - float(camera[1])
        spots.append(
            (
                away_x * right_x + away_y * right_y,
                away_x * ahead_x + away_y * ahead_y,
            )
        )
    if all(ahead > 0.0 for _, ahead in spots):
        bearings = [side / ahead for side, ahead in spots]
    else:
        bearings = [side / HALF for side, _ in spots]
    least = min(bearings)
    if held is not None and held in CORNERS:
        if bearings[CORNERS.index(held)] <= least + UPRIGHT_SLACK:
            return held
    return CORNERS[bearings.index(least)]


def rays(box: Box) -> np.ndarray:
    """The axis rays: one segment per axis, from the data's origin to the box's far wall.

    As in the 2D window, an axis is drawn at zero, or at the box's edge when zero is
    outside it. Returns six points in world coordinates, a segment per consecutive pair,
    in x, y, z order.
    """
    origin = np.clip(
        [float(box.across(0.0)), float(box.along(0.0)), float(box.up(0.0))], -HALF, HALF
    )
    points = np.repeat(origin[None, :], 6, axis=0)
    for axis in range(3):
        points[2 * axis + 1, axis] = HALF
    return points.astype(np.float32)


def brightened(
    shading: np.ndarray, colors: str | Sequence[str], parts: np.ndarray | None = None
) -> np.ndarray:
    """Per-vertex colors: the surface's color scaled by each vertex's brightness.

    A numeric shape is drawn in several colors, `Surface.colors`: each vertex in that of
    its part, by the number in `parts` (see `Drawing`), around the end of the colors if
    there are more parts.
    """
    each = (colors,) if isinstance(colors, str) else colors
    channels = np.array([_channels(color) for color in each], dtype=np.float32)
    rgb = channels[0] if parts is None else channels[parts % len(channels)]
    scale = np.clip(np.asarray(shading, dtype=np.float32), 0.0, 1.0)[:, None]
    found = np.ones((int(np.size(shading)), 4), dtype=np.float32)
    found[:, :3] = rgb * scale
    return found


def edged(
    shades: np.ndarray,
    colors: str | Sequence[str],
    parts: np.ndarray | None = None,
    lone: np.ndarray | None = None,
) -> np.ndarray:
    """Per-point colors of the mesh lines drawn over a shaded surface: the surface's
    color at `EDGE` brightness, one per point of `shades` (the lines' wire shading,
    which they don't follow). `parts` are as in `brightened`. The `lone` points, whose
    lines are on no panel, keep their shading: they are drawn on the background, where
    the dark color of an edge would hardly show."""
    edge = np.full(int(np.size(shades)), EDGE)
    if lone is not None:
        edge = np.where(lone, shades, edge)
    return brightened(edge, colors, parts)


def _channels(color: str) -> tuple[float, float, float]:
    """The channels of `#rrggbb` (or `#rgb`), each from zero to one.

    Parsed here rather than by a toolkit, since this module is toolkit-free. Plot
    colors come from the palettes in `model`, which use this format.
    """
    text = color.lstrip("#")
    if len(text) == 3:
        text = "".join(digit * 2 for digit in text)
    red, green, blue = (int(text[at : at + 2], 16) / 255.0 for at in (0, 2, 4))
    return red, green, blue


def ticks(low: float, high: float, count: int = TICKS) -> list[float]:
    """About `count` round tick values for an axis.

    Steps are 1, 2, 2.5 or 5 times a power of ten, which are easy to read.
    """
    span = float(high) - float(low)
    if not np.isfinite(span) or span <= 0:
        return []
    rough = span / max(count, 1)
    step = 10.0 ** np.floor(np.log10(rough))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        if step * multiple >= rough:
            step *= multiple
            break
    slack = step * 1e-6
    first = np.ceil((low - slack) / step) * step
    found = np.arange(first, high + slack, step)
    return [0.0 if abs(value) < slack else float(value) for value in found]
