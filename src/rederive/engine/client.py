"""The half of the engine the app may hold: everything that is cheap to import.

The worker half is the mathematics (`pipeline`, `to_sympy`, `from_sympy`, `factor`,
`expand`, `solve` and their dependencies). It imports sympy and runs in the worker,
loaded by `worker.serve`. The app process never imports it: it sends a tree and gets a
`Result` back.

This module must not import sympy, directly or indirectly. Sympy is some four hundred
modules, a third of a second and thirty-odd megabytes, and the worker loads its own copy
anyway. Without it the app can still author, draw, navigate and save a worksheet, so a
session keeps working while the engine is down.

The worker-death exceptions live here rather than in `remote` because other transports
(e.g. a browser port) need them too; recovery lives in `policy` for the same reason.
`remote` keeps only the child-process machinery.

This module offers:

* The exceptions a dead worker raises.
* `Amount` and `Result` from `boundary`.
* `Context` and its settings, which the app edits and the worker only reads.
* `replace` and `main_order`, which read the tree rather than compute with it.
* The questions menus ask before prompting the user. They are syntactic on purpose:
  Derive decides whether to ask for a factoring amount from how an expression is
  *written*, not its value, so a tree walk suffices.

`tests/test_packages.py` fails if anything imported here reaches sympy.
"""

from __future__ import annotations

from enum import Enum, auto

from rederive.engine.boundary import Amount, PlotForm, Result
from rederive.engine.context import (
    Angle,
    Branch,
    Context,
    Definition,
    Direction,
    Domain,
    DomainKind,
    Precision,
    RANDOM_START,
    StepLimitExceeded,
    TrigPower,
    domain_of_node,
    library_definition,
    reporting,
)
from rederive.engine.ordering import ORDER_LIST, main_order
from rederive.engine.replacing import Replacement, replace
from rederive.model.expr import Kind, Node
from rederive.syntax.names import CONSTANTS

__all__ = [
    "ORDER_LIST",
    "RANDOM_START",
    "Amount",
    "Angle",
    "Branch",
    "Context",
    "Definition",
    "Direction",
    "Domain",
    "DomainKind",
    "EngineAborted",
    "EngineBug",
    "EngineDied",
    "EngineDown",
    "EngineError",
    "EngineMemoryExceeded",
    "EngineStepLimit",
    "PlotForm",
    "Precision",
    "Replacement",
    "Result",
    "StepLimitExceeded",
    "TrigPower",
    "decomposes",
    "domain_of_node",
    "equations_in",
    "expansion_needs_amount",
    "library_definition",
    "main_order",
    "replace",
    "reporting",
]


class EngineError(Exception):
    """Base class for failures of an engine call due to the worker."""

    #: Path of the file holding the dead worker's output, if any.
    log: str = ""


class EngineAborted(EngineError):
    """The user pressed Esc and the computation was taken away."""


class EngineMemoryExceeded(EngineError):
    """The worker met the memory cap, from the inside or from the watchdog."""


class EngineStepLimit(EngineError):
    """The command took more program steps than the session allows (see
    `Context.step_limit`), or nested calls of defined functions deeper than the engine
    allows, and was abandoned like an aborted one. The message says which."""


class EngineDied(EngineError):
    """The worker went away for a reason neither it nor the user chose."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(f"{message} - see {log}" if log else message)
        self.log = log


class EngineDown(EngineError):
    """There is no worker and starting one is not working."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(f"{message} - see {log}" if log else message)
        self.log = log


class EngineBug(EngineError):
    """The engine raised, which it promises never to do on parser output.

    The worker survives this, so only the command is lost.
    """

    def __init__(self, message: str, traceback_text: str = "") -> None:
        super().__init__(message)
        self.traceback_text = traceback_text


def decomposes(node: Node) -> bool:
    """Whether `node` is written as a rational number.

    Derive doesn't ask for a factoring amount for a number, since it is decomposed into
    primes regardless. The test is on how the expression is written, not its value:
    `1234567890/49` qualifies, but `10!` doesn't, and Derive asks for an amount for it.
    """
    if node.kind is Kind.NUMBER:
        return True
    if node.kind is Kind.UNOP and node.value in ("-", "+"):
        return all(decomposes(child) for child in node.children)
    if node.kind is Kind.BINOP and node.value == "/":
        return all(decomposes(child) for child in node.children)
    return False


class _Position(Enum):
    """Where Expand encounters a name, including through an assignment."""

    SCALAR = auto()
    OPERAND = auto()
    ROOT_SUMS_ONLY = auto()
    SELECTED_LOG = auto()
    NESTED_LOG = auto()


def expansion_needs_amount(node: Node, context: Context | None = None) -> bool:
    """Whether an expansion amount can affect a fraction, root sum or logarithm.

    As in the original, Expand asks about a denominator only at the top level, as in
    `x^2/x` but not `2/x + 1/x`. Root sums and complex logarithms can be terms of an
    antiderivative. A complex declaration alone suffices for a selected logarithm.
    """
    if node.kind is Kind.BINOP and node.value == "/":
        return True
    pending = [(node, _Position.SCALAR)]
    visited: set[tuple[str, _Position]] = set()
    while pending:
        part, position = pending.pop()
        in_log = position in (_Position.SELECTED_LOG, _Position.NESTED_LOG)
        children = part.children
        if in_log and _negative_square_root(part):
            return True
        if part.kind is Kind.NAME:
            name = str(part.value)
            if in_log and name == "#i":
                return True
            if context and name not in CONSTANTS and (name, position) not in visited:
                visited.add((name, position))
                if (value := context.assigned(name)) is not None:
                    pending.append((value, position))
                elif position is _Position.SELECTED_LOG and (
                    context.domain(name).kind is DomainKind.COMPLEX
                ):
                    return True
            continue
        if part.kind is Kind.CALL:
            head, children = children[0], children[1:]
            if head.value in ("EXP", "MAP") and not in_log:
                # EXP holds its exponent. MAP evaluates its body only for its effects.
                position = _Position.ROOT_SUMS_ONLY
            elif head.value == "ROOT_SUM" and len(children) == 3:
                if _fixed_polynomial(children[0], children[1], context):
                    return True
                # The root can be nonreal. Only nested root sums can be expanded here.
                position = _Position.ROOT_SUMS_ONLY
            if head.value in ("LN", "LOG"):
                if position is _Position.SCALAR:
                    position = _Position.SELECTED_LOG
                elif position is _Position.OPERAND:
                    position = _Position.NESTED_LOG
        if position is _Position.SCALAR and part.kind not in (
            Kind.VECTOR, Kind.SET, Kind.REL, Kind.ASSIGN, Kind.FUNDEF,
        ):
            position = _Position.OPERAND
        if part.kind is Kind.BINOP and part.value == "^" and not in_log:
            # Root sums are substituted even in exponents. Logarithms are left alone.
            base, exponent = children
            pending.append((exponent, _Position.ROOT_SUMS_ONLY))
            pending.append((base, position))
        else:
            pending.extend((child, position) for child in children)
    return False


def _negative_square_root(node: Node) -> bool:
    """A square root of a written negative number, as SQRT or a half power."""
    if node.kind is Kind.CALL and len(node.children) == 2:
        head, base = node.children
        if head.value != "SQRT":
            return False
    elif node.kind is Kind.BINOP and node.value == "^":
        base, power = node.children
        if power.kind is not Kind.BINOP or power.value != "/":
            return False
        top, bottom = power.children
        if top.value != "1" or bottom.value != "2":
            return False
    else:
        return False
    return base.kind is Kind.UNOP and base.value == "-" and decomposes(base)


def _fixed_polynomial(polynomial: Node, variable: Node, context: Context | None) -> bool:
    """A ROOT_SUM with parameters in its polynomial stays inert (see to_sympy).
    Parameters in the summand alone do not prevent expansion.
    """
    if variable.kind is not Kind.NAME:
        return False
    pending = [polynomial]
    visited: set[str] = set()
    found = False
    while pending:
        part = pending.pop()
        if part.kind is Kind.NAME:
            name = str(part.value)
            if name == variable.value:
                found = True
            elif name not in CONSTANTS and name not in visited:
                value = context.assigned(name) if context else None
                if value is None:
                    return False
                visited.add(name)
                pending.append(value)
        else:
            pending.extend(part.children[1:] if part.kind is Kind.CALL else part.children)
    return found


def equations_in(node: Node) -> int:
    """How many equations `node` is a system of, or zero if it isn't one.

    The UI needs this before prompting: a system of E equations in more than E variables
    asks for variables E times, a scalar equation at most once. Like `decomposes` it is
    syntactic: a system is a vector of relations or expressions as written. An element
    written as several relations counts each, as `equations_of` reads it: a vector or
    conjunction of relations, or an equation between vectors, so `[[x, y] = [1, 2], z =
    3]` is three equations. An equation whose sides are vectors only once computed, as
    `s . M = s` may be, counts as one.
    """
    if node.kind is not Kind.VECTOR or not node.children:
        return 0
    count = 0
    for child in node.children:
        if child.kind in _NO_EQUATION or _between_vectors(child):
            relations = _relations_written(child)
            if not relations:
                return 0
            count += relations
        else:
            count += 1
    return count


def _relations_written(node: Node) -> int:
    """How many relations an element of a system is written as, or zero if it is no
    relation, vector or conjunction of them, or equation between vectors of one
    length."""
    if node.kind in (Kind.VECTOR, Kind.AND):
        parts = [_relations_written(child) for child in node.children]
        return 0 if not parts or 0 in parts else sum(parts)
    if _between_vectors(node):
        return _paired(*node.children)
    return 1 if node.kind is Kind.REL else 0


def _paired(left: Node, right: Node) -> int:
    """How many equations the vectors `left` and `right` equated element by element are,
    or zero if their lengths differ."""
    if len(left.children) != len(right.children) or not left.children:
        return 0
    counts = [
        _paired(one, other) if one.kind is other.kind is Kind.VECTOR else 1
        for one, other in zip(left.children, right.children, strict=True)
    ]
    return 0 if 0 in counts else sum(counts)


def _between_vectors(node: Node) -> bool:
    """Whether `node` is written as an equation between two vectors."""
    return (
        node.kind is Kind.REL
        and node.value == "="
        and all(child.kind is Kind.VECTOR for child in node.children)
    )


#: Vector element kinds that can't be one equation of a system; a vector or conjunction
#: may be several (see `_relations_written`). Any other element is a relation, or an
#: expression `u` read as `u = 0` by `equations_of`.
_NO_EQUATION = frozenset(
    {
        Kind.VECTOR,
        Kind.STRING,
        Kind.NOT,
        Kind.AND,
        Kind.OR,
        Kind.XOR,
        Kind.IMP,
        Kind.IFF,
        Kind.ASSIGN,
        Kind.FUNDEF,
        Kind.DOMAIN,
    }
)
