"""Marching squares: where a grid of values crosses zero, cell by cell.

Shared by the browser's implicit curves, whose zero contour is drawn as a stroke (the
desktop gets that from pyqtgraph), and by implicit surfaces, whose mesh lines are the
zero contours of slices of their grid (see `plot/surface.py`). A slice of the grid is
a face of its cubes, so the lines found here lie on the edges of the surface's
triangles, which marching cubes builds by the same rule.

Pure numpy, so the browser's worker runs the same module.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BOTTOM", "CASES", "LEFT", "RIGHT", "TOP", "contour", "crossed"]

#: The four edges of a cell, from corner k to corner k+1 of the corners in perimeter
#: order from the lower left: along x at the lower y, along y at the higher x, along x
#: at the higher y, and along y at the lower x. Marching squares crosses at most two.
BOTTOM, RIGHT, TOP, LEFT = 0, 1, 2, 3

#: Edge pairs the contour crosses for each of the sixteen corner sign combinations,
#: bit k set where corner k is positive. In the two ambiguous saddle cases (opposite
#: corners positive), the segments always cut off the negative corners, rather than
#: following the center value, so contours don't flicker as the grid changes during a
#: drag, and the faces of an implicit surface's cubes are cut the same way from both
#: sides.
CASES: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((LEFT, BOTTOM),),
    2: ((BOTTOM, RIGHT),),
    3: ((LEFT, RIGHT),),
    4: ((RIGHT, TOP),),
    5: ((LEFT, TOP), (BOTTOM, RIGHT)),
    6: ((BOTTOM, TOP),),
    7: ((LEFT, TOP),),
    8: ((TOP, LEFT),),
    9: ((TOP, BOTTOM),),
    10: ((TOP, RIGHT), (LEFT, BOTTOM)),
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
    xs: np.ndarray, ys: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the zero contour of a grid as one stroke with gaps between segments.

    The segments are those `crossed` finds, each end placed on its edge by linear
    interpolation. They are left unjoined, since joining them into paths would make
    no visible difference.
    """
    values = np.asarray(values, dtype=np.float64)
    i, j, first, second = crossed(values)
    if not i.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    across = (float(xs[-1]) - float(xs[0])) / (len(xs) - 1)
    up = (float(ys[-1]) - float(ys[0])) / (len(ys) - 1)
    edges = _crossings(_corners(values), float(xs[0]), float(ys[0]), across, up)
    gap = np.full(i.size, np.nan)
    drawn = []
    for along in (0, 1):
        placed = np.stack([np.broadcast_to(edge[along], edge[0].shape) for edge in edges])
        # Three entries per segment: the two ends and a NaN gap that keeps the next
        # segment from being joined to it.
        ends = (placed[first, i, j], placed[second, i, j], gap)
        drawn.append(np.stack(ends, axis=1).ravel())
    return drawn[0], drawn[1]


def _corners(values: np.ndarray) -> tuple[np.ndarray, ...]:
    """The values at each cell's four corners, in perimeter order from the lower
    left."""
    return (values[:-1, :-1], values[1:, :-1], values[1:, 1:], values[:-1, 1:])


def _crossings(
    corners: tuple[np.ndarray, ...], x0: float, y0: float, across: float, up: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Linearly interpolate where the contour meets each of a cell's four edges.

    All four are computed for every cell, which is simpler than computing only the
    ones each case needs, and cheap for grids of at most a quarter million cells.
    """
    shape = corners[0].shape
    i = np.arange(shape[0], dtype=np.float64)[:, None] + np.zeros(shape[1])
    j = np.arange(shape[1], dtype=np.float64)[None, :] + np.zeros((shape[0], 1))
    left, bottom = x0 + i * across, y0 + j * up

    def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            span = b - a
            share = np.where(span == 0.0, 0.5, -a / np.where(span == 0.0, 1.0, span))
        return np.clip(share, 0.0, 1.0)

    return [
        (left + between(corners[0], corners[1]) * across, bottom),
        (left + across, bottom + between(corners[1], corners[2]) * up),
        (left + between(corners[3], corners[2]) * across, bottom + up),
        (left, bottom + between(corners[0], corners[3]) * up),
    ]
