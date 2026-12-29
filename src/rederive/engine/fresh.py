"""Isolate command state while retaining bounded caches of pure results.

SymPy's assumption queries and some heuristics draw random numbers. Start
their generators from a known seed on every command. Binders, substitutions,
worksheet numerals and proof scratch space belong to the current command.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from sympy.core import random as sympy_random

__all__ = ["afresh", "forgotten"]

P = ParamSpec("P")
R = TypeVar("R")

_CACHES: list[Callable[[], None]] = []


def forgotten(clear: Callable[[], None]) -> Callable[[], None]:
    """Register `clear` to empty one of the engine's caches at the start of each
    command; returns it."""
    _CACHES.append(clear)
    return clear


def afresh(command: Callable[P, R]) -> Callable[P, R]:
    """Reset only the state owned by a command."""

    @functools.wraps(command)
    def seeded(*args: P.args, **kwargs: P.kwargs) -> R:
        sympy_random.seed(0)
        for clear in _CACHES:
            clear()
        return command(*args, **kwargs)

    return seeded
