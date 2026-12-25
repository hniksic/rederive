"""Point readings and feature descriptions shared by Qt and the plot worker."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rederive.plot import evaluate
from rederive.plot.model import reading
from rederive.plot.protocol import PARAMETRIZED, PlotKind


@dataclass(frozen=True)
class Reading:
    words: str
    point: tuple[float, float] | None = None
    chip: tuple[tuple[str, float], ...] = ()


def read(plot: Any, at: float, degrees: bool) -> Reading:
    """Evaluate the exact marker position once for display, copy and author."""
    at = float(at)
    parameter = plot.kind in PARAMETRIZED
    name = plot.parameter if parameter else plot.variable
    if parameter:
        horizontal, vertical = evaluate.placed(plot.pair, plot.polar, degrees)
        x, y = _one(horizontal, at), _one(vertical, at)
    else:
        x, y = at, _one(plot.closure, at)
    words = f"Tracing {plot.named}"
    if not (np.isfinite(x) and np.isfinite(y)):
        return Reading(f"{words}: not real and finite at {name} = {reading(at)}")
    chip = [(name, at)]
    words += f"   {name} = {reading(at)}"
    if parameter:
        if plot.kind is PlotKind.POLAR and plot.closure is not None:
            words += f"   {plot.coordinate} = {reading(_one(plot.closure, at))}"
        words += f"   x = {reading(x)}"
        chip.append(("x", x))
    chip.append(("y", y))
    return Reading(f"{words}   y = {reading(y)}", (x, y), tuple(chip))


def _one(f: Callable[..., np.ndarray], at: float) -> float:
    """Evaluate a closure at one point, returning NaN where it has no value."""
    try:
        return float(np.asarray(f(np.array([at], dtype=np.float64)))[0])
    except Exception:
        return float("nan")


def feature(variable: str, found: Any, crossed: Sequence[str]) -> str:
    """Name a feature using the variable and curves of the scan."""
    where = f"at {variable} = {reading(found.x)}"
    if found.kind is not evaluate.CROSSING:
        return f"{found.kind} {where}"
    if 0 <= found.other < len(crossed):
        return f"intersection with {crossed[found.other]} {where}"
    return f"intersection {where}"
