"""One scalar region, from its operands to its chosen worksheet form.

The builder supplies completed operands. The arithmetic writer names
them for the duration of a calculation. Basis selection runs once.
A change of basis produces new arithmetic over the same names, which
the writer collects before returning it to the value constructors.
Callers supplying raw operands also supply their argument constructor
and use the arithmetic view alone.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import sympy as sp

from rederive.engine import budget, sealing, trigonometry
from rederive.engine.context import Context
from rederive.engine.logarithms import LogView
from rederive.engine.normal import arithmetic_in, normal_form_in
from rederive.engine.rewriting import forced

__all__ = ["scalar_form"]


def scalar_form(
    value: sp.Basic,
    context: Context,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
    *,
    constructed: bool = False,
) -> sp.Basic:
    """Collect, choose a basis and read out the resulting coefficients.

    The basis depends only on the collected arithmetic. A change of
    frequency can move a product to the constant column, where it can
    join another logarithm. Keep all logarithm columns live until that point.
    """
    prepare = None if constructed else finish or partial(normal_form_in, context=context)
    writer = arithmetic_in(context, prepare)

    def collect(factors: sp.Basic) -> sp.Basic:
        collected = writer.finished(factors)
        if not constructed or not trigonometry.involves_waves(collected):
            return collected
        reach = sealing.Seal({sealing.REACH})
        chosen = forced(
            reach.sealed(collected),
            lambda v: trigonometry.region(v, context, calls=writer.calls),
        )
        chosen = reach.restored(chosen, "choosing a basis")
        return collected if chosen == collected else writer.finished(chosen)

    if not value.has(sp.log):
        return collect(value)

    def with_logs() -> sp.Basic:
        # Even with constructed operands, a split or join may introduce
        # a new argument. Its arithmetic gets a region of its own.
        new_argument = finish or partial(scalar_form, context=context)
        logs = LogView(context, writer.calls, new_argument)
        factors = logs.lower(value, prepare)
        return logs.write(collect(factors))

    written = budget.within(budget.NORMAL_FORM, with_logs)
    return value if written is None else written
