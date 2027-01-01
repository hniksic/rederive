"""Marching squares: where a grid of values crosses zero, cell by cell.

Shared by implicit curves, whose zero contour both the desktop and the browser draw as
a stroke, and by implicit surfaces, whose mesh lines are the zero contours of slices of
their grid (see `plot/surface.py`). A slice of the grid is a face of its cubes, so the
lines found here lie on the edges of the surface's triangles, which marching cubes
builds by the same rule.

Pure numpy, so the browser's worker runs the same module.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["BOTTOM", "CASES", "LEFT", "RIGHT", "TOP", "contour", "crossed"]

#: The four edges of a cell, from corner k to corner k+1 of the corners in perimeter
#: order from the lower left: along x at the lower y, along y at the higher x, along x
#: at the higher y, and along y at the lower x. Marching squares crosses at most two.
BOTTOM, RIGHT, TOP, LEFT = 0, 1, 2, 3

#: A linear crossing loses half its range in one bisection. Allow some curvature
#: and give steep transitions down to 1/4096 of a grid step a chance to resolve.
HELD_FRACTION = 0.75
MAX_DEPTH = 12

#: Edge pairs the contour crosses for each of the sixteen corner sign combinations, bit k
#: set where corner k is positive. Each pair runs with the positive side on its right, so
#: that a segment ends on the edge where the next cell's begins. In the two ambiguous
#: saddle cases (opposite corners positive), the segments always cut off the negative
#: corners, rather than following the center value, so contours don't flicker as the grid
#: changes during a drag, and the faces of an implicit surface's cubes are cut the same
#: way from both sides.
CASES: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((LEFT, BOTTOM),),
    2: ((BOTTOM, RIGHT),),
    3: ((LEFT, RIGHT),),
    4: ((RIGHT, TOP),),
    5: ((LEFT, TOP), (RIGHT, BOTTOM)),
    6: ((BOTTOM, TOP),),
    7: ((LEFT, TOP),),
    8: ((TOP, LEFT),),
    9: ((TOP, BOTTOM),),
    10: ((TOP, RIGHT), (BOTTOM, LEFT)),
    11: ((TOP, RIGHT),),
    12: ((RIGHT, LEFT),),
    13: ((RIGHT, BOTTOM),),
    14: ((BOTTOM, LEFT),),
}


def crossed(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The segments of the zero contour of a grid, found by marching squares.

    Each segment is given by the cell it crosses, `i` and `j` for the cell from
    `values[i, j]` to `values[i+1, j+1]`, and the two edges of that cell it joins, as
    four arrays with one entry per segment. A value above zero is positive, and zero
    or below is not.

    Cells with any non-finite corner are skipped. Otherwise `SQRT(x) = y` would get a
    spurious wall along the y axis from comparisons against NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    corners = _corners(values)
    real = np.isfinite(corners[0])
    for value in corners[1:]:
        real &= np.isfinite(value)
    with np.errstate(invalid="ignore"):
        case = sum((value > 0.0).astype(np.int8) << k for k, value in enumerate(corners))
    case = np.where(real, case, 0)
    found: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for number, pairs in CASES.items():
        i, j = np.nonzero(case == number)
        if i.size:
            found.extend((i, j, first, second) for first, second in pairs)
    if not found:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    return (
        np.concatenate([one[0] for one in found]),
        np.concatenate([one[1] for one in found]),
        np.concatenate([np.full(one[0].size, one[2]) for one in found]),
        np.concatenate([np.full(one[0].size, one[3]) for one in found]),
    )


def contour(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    f: Callable[..., np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the zero contour of a grid as one stroke, with a NaN after each piece.

    The segments are those `crossed` finds, each end placed on its edge by linear
    interpolation. Given the field `f`, check the sign changes before joining the
    segments into paths, which Qt draws in half the time it takes for as many separate
    segments.
    """
    values = np.asarray(values, dtype=np.float64)
    i, j, first, second = crossed(values)
    if not i.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    # Neighboring cells share a crossing. Check and place it once for both.
    width = values.shape[1]
    edges, inverse = np.unique(
        [_numbered(i, j, first, width), _numbered(i, j, second, width)],
        return_inverse=True,
    )
    starts, ends = inverse.reshape(2, -1)
    node, rising = np.divmod(edges, 2)
    i, j = np.divmod(node, width)
    ii, jj = i + (rising == 0), j + rising
    start = xs[i], ys[j], values[i, j]
    end = xs[ii], ys[jj], values[ii, jj]
    if f is not None:
        found = _refine(f, start, end)
        keep = found[starts] & found[ends]
        starts, ends = starts[keep], ends[keep]
    path = _joined(starts, ends)
    x0, y0, here = start
    x1, y1, there = end
    with np.errstate(all="ignore"):
        share = here / (here - there)
    x = x0 + share * (x1 - x0)
    y = y0 + share * (y1 - y0)
    return np.where(path < 0, np.nan, x[path]), np.where(path < 0, np.nan, y[path])


type _Endpoint = tuple[np.ndarray, np.ndarray, np.ndarray]


def _refine(
    f: Callable[..., np.ndarray], start: _Endpoint, end: _Endpoint
) -> np.ndarray:
    """Which sign changes look like zeros, as opposed to jumps or poles?

    Bisect each edge in place, keeping the half with the sign change. On even
    a very steep slope the difference in values eventually halves with the width.
    Across a branch cut it persists, and at a pole it grows. Most edges pass
    after one midpoint, so only the doubtful ones need further samples.
    """
    x0, y0, a = start
    x1, y1, b = end
    found = (a == 0) | (b == 0)
    pending = np.flatnonzero(~found)
    with np.errstate(all="ignore"):
        limit = HELD_FRACTION * np.abs(a - b)
        for _ in range(MAX_DEPTH):
            if not pending.size:
                break
            x = (x0[pending] + x1[pending]) / 2
            y = (y0[pending] + y1[pending]) / 2
            middle = f(x, y)
            same = (middle > 0) == (a[pending] > 0)
            for mask, (xs, ys, values) in ((same, start), (~same, end)):
                at = pending[mask]
                xs[at], ys[at], values[at] = x[mask], y[mask], middle[mask]
            gap = np.abs(a[pending] - b[pending])
            found[pending] = (middle == 0) | (gap <= limit[pending])
            pending = pending[np.isfinite(middle) & ~found[pending]]
    return found


def _corners(values: np.ndarray) -> tuple[np.ndarray, ...]:
    """The values at each cell's four corners, in perimeter order from the lower
    left."""
    return (values[:-1, :-1], values[1:, :-1], values[1:, 1:], values[:-1, 1:])


def _numbered(i: np.ndarray, j: np.ndarray, edge: np.ndarray, width: int) -> np.ndarray:
    """The numbers of the edges `edge` of cells `i`, `j` in the whole grid, `width`
    nodes along y, where the two cells an edge lies between give it the same number.

    The edge along x from node `i, j` is `2*(i*width + j)`, and the one along y is one
    more.
    """
    i = i + (edge == RIGHT)
    j = j + (edge == TOP)
    return 2 * (i * width + j) + ((edge == LEFT) | (edge == RIGHT))


def _joined(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The segments from `starts` to `ends` as paths, with -1 after each.

    At most one segment starts at an edge and at most one ends there (see `CASES`). A
    path begins at an edge where no segment ends, or anywhere on a closed curve, whose
    path returns to the edge it began at.
    """
    after = dict(zip(starts.tolist(), ends.tolist(), strict=True))
    path: list[int] = []
    for start in np.setdiff1d(starts, ends).tolist() + starts.tolist():
        if start not in after:
            continue
        at: int | None = start
        while at is not None:
            path.append(at)
            at = after.pop(at, None)
        path.append(-1)
    return np.array(path, dtype=np.int64)
