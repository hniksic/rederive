"""Mapping the plot box onto the 3D cube, independent of any mesh.

The web UI uses only scalar coordinates here, so numpy stays in the worker.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rederive.plot.model import written
from rederive.plot.view import Spans

WORLD = 10.0
HALF = WORLD / 2
TICKS = 5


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

    def across(self, values: Any) -> Any:
        return place(values, self.x, WORLD)

    def along(self, values: Any) -> Any:
        return place(values, self.y, WORLD)

    def up(self, values: Any) -> Any:
        return place(values, self.z, WORLD)

    def rays(self) -> list[list[float]]:
        """Axes from the origin, clamped to the walls, to the three far faces."""
        origin = [
            max(-HALF, min(HALF, f(0.0))) for f in (self.across, self.along, self.up)
        ]
        points = [origin.copy() for _ in range(6)]
        for axis in range(3):
            points[2 * axis + 1][axis] = HALF
        return points


def place(values: Any, span: tuple[float, float], length: float) -> Any:
    """Map data coordinates in `span` onto `length` world units, centered at zero."""
    low, high = float(span[0]), float(span[1])
    width = high - low
    if isinstance(values, (float, int)):
        if not math.isfinite(width) or not width:
            return 0.0
        return length * ((values - low) / width - 0.5)
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(width) or width == 0:
        return np.zeros_like(array)
    return length * ((array - low) / width - 0.5)


def ticks(low: float, high: float, count: int = TICKS) -> list[float]:
    """About `count` round tick values for an axis.

    Steps are 1, 2, 2.5 or 5 times a power of ten, which are easy to read.
    """
    span = float(high) - float(low)
    if not math.isfinite(span) or span <= 0:
        return []
    rough = span / max(count, 1)
    step = 10.0 ** math.floor(math.log10(rough))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        if step * multiple >= rough:
            step *= multiple
            break
    slack = step * 1e-6
    first = math.ceil((low - slack) / step) * step
    found = (first + i * step for i in range(count + 2))
    return [
        0.0 if abs(value) < slack else float(value)
        for value in found
        if value <= high + slack
    ]


def describe(box: Box) -> dict[str, Any]:
    """Describe the box the vertices are placed in.

    World units are for drawing (the fixed cube the three ranges are stretched onto);
    data units are for display, as in the desktop's box fields and axis labels.

    Display values and tick labels are formatted here with the same function the
    desktop uses, so both show numbers identically. Each tick carries its world
    coordinate, so the page only has to project it.
    """
    return {
        "world": float(WORLD),
        "center": [float(value) for value in box.center],
        "lengths": [float(value) for value in box.lengths],
        "zrange": [float(box.z[0]), float(box.z[1])],
        "ranges": [float(v) for span in box.spans for v in span],
        "reading": {
            "center": [written(value) for value in box.center],
            "lengths": [written(value) for value in box.lengths],
            "z": [written(box.z[0]), written(box.z[1])],
        },
        "rays": [float(value) for point in box.rays() for value in point],
        "ticks": {
            "x": _marks(box.x, box.across),
            "y": _marks(box.y, box.along),
            "z": _marks(box.z, box.up),
        },
    }


def _marks(
    span: tuple[float, float], place: Callable[..., Any]
) -> list[dict[str, Any]]:
    """Return the ticks of one axis, each with its world coordinate and label.

    Use the same ticks and labels as the desktop so the page formats nothing.
    """
    return [
        {"at": float(place(value)), "text": written(value)}
        for value in ticks(span[0], span[1])
    ]
