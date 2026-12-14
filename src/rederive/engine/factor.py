"""Factor: the command, on top of `factoring` and the Simplify pipeline.

Derive's Factor is Simplify followed by factoring, so its answer may be Simplify's work:
Derive factors `SIN(x)^2 - 1` to `-COS(x)^2` because its Simplify gives `-COS(x)^2` too.

The pipeline runs at Exact precision regardless of the session, factoring runs next, and
rounding last. Radical factoring must reach `SQRT(2)` before Approximate mode shows it as
`1.41421`; rounding first would leave a float with nothing to factor.

`factor` works on any subtree, so the session can factor a highlighted selection.

A matrix amount writes a matrix as a product of matrices (see `matrix_factoring`). What
it is asked to factor is decided on the simplified expression, so a name assigned a
matrix or a product of matrices is factored like one written out. Where that makes no
product, the command does nothing and says why (see `Result.unfactored`), as the function
`FACTOR(u, Turing)` stands for a `u` it can't factor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import sympy as sp

from rederive.engine.boundary import DEFAULT_AMOUNT, Amount, Result
from rederive.engine.context import Context, Precision
from rederive.engine.factoring import factored_expression
from rederive.engine.fresh import afresh
from rederive.engine.from_sympy import deep, from_sympy
from rederive.engine.matrix_factoring import MATRIX_AMOUNTS, matrix_product
from rederive.engine.printer import shadowing_built_ins
from rederive.engine.solving import minting
from rederive.engine.approximation import approximated, noting_approximations
from rederive.engine.pipeline import simplified, top_level_equation
from rederive.engine.vectors import matrix_of
from rederive.model.expr import Node

__all__ = ["NOT_A_MATRIX", "NO_MATRIX_FACTORS", "factor", "factored"]

#: Why a matrix amount made no product of matrices (see `Result.unfactored`): the
#: expression is no matrix of expressions, or it is one that the amount can't factor
#: (the zero matrix has no Gram-Schmidt factors) or can't decide a pivot of. The amount
#: is named as the factorization is, not as the menu spells it to mark its key.
NOT_A_MATRIX = "The {amount} factorization is only for a matrix"
NO_MATRIX_FACTORS = "No {amount} factorization of this matrix was found"


@deep
@afresh
@noting_approximations
@shadowing_built_ins
def factor(
    node: Node,
    context: Context | None = None,
    amount: Amount = DEFAULT_AMOUNT,
    variables: Sequence[str] = (),
) -> Result:
    """Derive's Factor: `node` written as a product.

    `variables` names the factorization variables in the order chosen, empty meaning
    all. A matrix amount that makes no product of matrices answers with the reason in
    `Result.unfactored`.
    """
    context = (context or Context()).fresh()
    if amount not in MATRIX_AMOUNTS:
        return from_sympy(factored(node, context, amount, variables), context)
    expression = _simplified(node, context)
    try:
        product = matrix_product(expression, amount, lambda e: approximated(e, context))
    except Exception:
        product = None
    if product is not None:
        return from_sympy(product, context)
    reason = NOT_A_MATRIX if matrix_of(expression) is None else NO_MATRIX_FACTORS
    return replace(
        from_sympy(expression, context),
        unfactored=reason.format(amount=amount.name.capitalize()),
    )


def factored(
    node: Node,
    context: Context | None = None,
    amount: Amount = DEFAULT_AMOUNT,
    variables: Sequence[str] = (),
) -> sp.Basic:
    """The factored sympy expression, before it is written back out, for an amount that
    factors an expression rather than a matrix.

    Like `simplified` for Simplify, this lets a caller keep computing without building
    an answer.
    """
    return factored_expression(
        _simplified(node, context or Context()),
        amount,
        variables,
        lambda e: approximated(e, context),
        content=amount is Amount.TRIVIAL,
    )


def _simplified(node: Node, context: Context) -> sp.Basic:
    """What Factor factors: `node` simplified exactly."""
    # A top-level equation keeps its form, so that it is expanded or factored as such.
    with minting(context):
        return simplified(
            node,
            context.with_precision(Precision.EXACT),
            top=top_level_equation(node),
        )
