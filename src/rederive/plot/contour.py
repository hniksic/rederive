"""Marching squares: where a grid of values crosses zero, cell by cell.

Shared by implicit curves, whose zero contour both the desktop and the browser draw as
a stroke, and by implicit surfaces, whose mesh lines are the zero contours of slices of
their grid (see `plot/surface.py`). A slice of the grid is a face of its cubes, so the
lines found here lie on the edges of the surface's triangles, which marching cubes
builds by the same rule.

Pure numpy, so the browser's worker runs the same module.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BOTTOM", "CASES", "LEFT", "RIGHT", "TOP", "contour", "crossed"]

#: The four edges of a cell, from corner k to corner k+1 of the corners in perimeter
#: order from the lower left: along x at the lower y, along y at the higher x, along x
#: at the higher y, and along y at the lower x. Marching squares crosses at most two.
BOTTOM, RIGHT, TOP, LEFT = 0, 1, 2, 3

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
    xs: np.ndarray, ys: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the zero contour of a grid as one stroke, with a NaN after each piece.

    The segments are those `crossed` finds, each end placed on its edge by linear
    interpolation. They are joined into paths, which Qt draws in half the time it takes
    for as many separate segments.
    """
    values = np.asarray(values, dtype=np.float64)
    i, j, first, second = crossed(values)
    if not i.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    across = (float(xs[-1]) - float(xs[0])) / (len(xs) - 1)
    up = (float(ys[-1]) - float(ys[0])) / (len(ys) - 1)
    width = values.shape[1]
    path = _joined(_numbered(i, j, first, width), _numbered(i, j, second, width))
    gap = path < 0
    node, rising = np.divmod(np.where(gap, 0, path), 2)
    i, j = np.divmod(node, width)
    # The two ends of a crossed edge are finite, and only one of them is above zero, so
    # they differ. Where their difference overflows, the share is 0.
    here, there = values[i, j], values[i + (rising == 0), j + rising]
    with np.errstate(all="ignore"):
        share = here / (here - there)
    x = float(xs[0]) + (i + np.where(rising, 0.0, share)) * across
    y = float(ys[0]) + (j + np.where(rising, share, 0.0)) * up
    return np.where(gap, np.nan, x), np.where(gap, np.nan, y)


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
