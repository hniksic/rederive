"""Data types shared by both halves of the engine.

An `Amount` goes to the worker and a `Result` comes back. This module imports nothing
that reaches sympy, so the app can use them without loading it (see
`rederive.engine.client`). Anything that needs an expression evaluated belongs on the
worker side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from rederive.model.expr import Node

__all__ = ["DEFAULT_AMOUNT", "Allowed", "Amount", "PlotForm", "Result"]


class Amount(StrEnum):
    """How hard Factor tries, spelled as in the menu.

    `raDical` is capitalized at its mnemonic letter (`R` is taken by Rational), which
    the menu reads off the word, as are `tUring` and `scHmidt`, which factor a matrix
    (`T` and `S` are taken by Trivial and Squarefree).
    """

    TRIVIAL = "Trivial"
    SQUAREFREE = "Squarefree"
    RATIONAL = "Rational"
    RADICAL = "raDical"
    COMPLEX = "Complex"
    TURING = "tUring"
    SCHMIDT = "scHmidt"


#: The default amount, per the manual and the menu.
DEFAULT_AMOUNT = Amount.RATIONAL


@dataclass(frozen=True)
class Result:
    """An expression as the worksheet holds it: the text and its tree.

    `node`'s spans index `text`.

    `value` is the exact answer, which differs from `node` only where a number is shown
    as something other than its ratio: one third *shown* as `0.3333333333` is still one
    third. The worksheet saves `node` and draws it, and the next command computes with
    `value` (see `model.session.Entry.exact`).

    `performed` is what the command's programs did to the session on the way, for the
    session to do after it: an `ASSIGN` tree for each global assigned or cleared (with
    its final value), and the `FUNDEF` and `DOMAIN` trees of definitions and
    declarations, in order (see `Store`).

    `displayed` holds the texts the command's `DISPLAY`s showed, in order, for the
    session to add before the answer, and `written` the last text a `WRITE` wrote, for
    the status line. `needs` names a file a `LOAD` asked for that the session hasn't
    looked for yet; the command then ended there, and the rest of the answer means
    nothing (see `FileNeeded`). `random` is the state of the random generator after the
    command's draws, None if it drew nothing (see `Context.random_state`).

    `unfactored` is why Factor, asked for a matrix amount, made no product of matrices,
    as the message for the user; the command then did nothing, and the rest of the
    answer is the expression simplified.

    `digits` is the count of significant digits the answer's decimals were written to:
    the session's `NotationDigits`, or the count of an `APPROX(u, n)` that is the whole
    expression, whose answer is written to `n` digits (see `Context.with_precision`).
    The worksheet draws the answer to that many, as Derive draws such an answer. None
    for a result the printer did not write.
    """

    node: Node
    text: str
    value: Node | None = None
    performed: tuple[Node, ...] = ()
    displayed: tuple[str, ...] = ()
    written: str | None = None
    needs: str | None = None
    random: int | None = None
    unfactored: str | None = None
    digits: int | None = None

    @property
    def exact(self) -> Node:
        """The tree to compute with: `value` if set, else `node`."""
        return self.node if self.value is None else self.value


@dataclass(frozen=True)
class Allowed:
    """The values a variable may take in a plot, as its declaration says.

    The ends of its interval are numbers here, for a picture, whatever expressions they
    were declared as. An end that is no number, such as a symbolic one, is none.
    """

    name: str
    integer: bool = False
    low: float = -math.inf
    high: float = math.inf
    closed_low: bool = False
    closed_high: bool = False

    def holds(self, value: float) -> bool:
        """Whether the variable may take `value`."""
        if self.integer and value != math.floor(value):
            return False
        above = value >= self.low if self.closed_low else value > self.low
        below = value <= self.high if self.closed_high else value < self.high
        return above and below


@dataclass(frozen=True)
class PlotForm(Result):
    """What a plot draws, as the Plot command's simplification finds it.

    Derive simplifies an expression before plotting it, programs running and their
    assignments to globals made, and plots the result. So does Rederive: the fields of
    `Result` are that simplification (`performed` and `random` for the session to take
    over as for Simplify), and the answer is drawn when it is a closed form, one that
    evaluates as numbers at every point by itself. An expression with no variable, data
    such as a matrix of points, is approximated rather than simplified exactly (see
    `engine.plot_form`).

    Where it isn't, `pointwise` is true and `node` is the expression as written, which is
    evaluated anew at each point the plot samples, programs running: a function defined
    by a program whose flow depends on the variable, a recursion standing on it, a
    built-in that only computes on numbers (`PRIMEPI(x)`), a `RANDOM` drawn at every
    point. Nothing the point evaluations do is kept.

    `variables` are the variables of what is drawn, most main first, without the names
    a program standing in it assigns, and `relation` the relation operator it comes to,
    if any (see `relation_of`). `allowed` has the values declared for each of the
    variables that has a declaration.
    """

    variables: tuple[str, ...] = ()
    relation: str | None = None
    pointwise: bool = False
    allowed: tuple[Allowed, ...] = ()
