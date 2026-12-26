"""Integration: how Simplify evaluates an `INT` head.

`integral` is the entry point; its answer depends only on the head. `indefinite` tries
each integration method in turn, `definite` corrects what sympy gets wrong between
limits, `periodic` sums what breaks in every period over an infinite range, `waves` finds
the zeros where it breaks, `proof` checks an answer before it is accepted, and `form`
chooses which antiderivative is printed.
"""

from __future__ import annotations

from rederive.engine.integration.indefinite import (
    cubic_antiderivative,
    integral,
    numerically,
)
from rederive.engine.integration.proof import agrees, proved_zero

__all__ = ["agrees", "cubic_antiderivative", "integral", "numerically", "proved_zero"]
