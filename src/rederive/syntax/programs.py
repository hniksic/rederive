"""The blocks a program is drawn in.

Derive 6 draws the body of a definition whose value is a program as a block of lines,
one statement to a line, and draws a statement that is itself a program the same way,
nested. A `PROG`, `LOOP` or `IF` anywhere else, the top level included, is the call it
is. The worksheet draws a program in this shape, and text for editing is laid out in it.
"""

from __future__ import annotations

from collections.abc import Iterator

from rederive.model.expr import Kind, Node
from rederive.syntax.names import EXIT

__all__ = ["block_name", "blocks", "defines_program", "exits", "lines"]

#: The constructs a block can be.
_BLOCKS = frozenset(("PROG", "LOOP", "IF"))


def block_name(node: Node) -> str | None:
    """The name of the construct `node` is, if it can be drawn as a block: a `PROG` or
    `LOOP` with statements, or an `IF` with one to three clauses."""
    if node.kind is not Kind.CALL or len(node.children) < 2:
        return None
    name = str(node.children[0].value)
    if name not in _BLOCKS or (name == "IF" and not 3 <= len(node.children) <= 5):
        return None
    return name


def lines(node: Node) -> tuple[Node, ...]:
    """What block `node` puts on lines of their own: the statements of a `PROG` or
    `LOOP`, the clauses of an `IF`, whose test is on the line it starts."""
    return node.children[2:] if block_name(node) == "IF" else node.children[1:]


def exits(node: Node) -> bool:
    """Whether `node` is `IF(test, exit)`, a block drawn on the one line `If test
    exit`."""
    if block_name(node) != "IF" or len(node.children) != 3:
        return False
    clause = node.children[2]
    return clause.kind is Kind.NAME and clause.value == EXIT


def defines_program(node: Node) -> bool:
    """Whether `node` defines a function whose body is a program."""
    return (
        node.kind is Kind.FUNDEF
        and len(node.children) == 2
        and block_name(node.children[1]) is not None
    )


def blocks(node: Node) -> Iterator[Node]:
    """The parts of `node` drawn as blocks: the body of a definition of a program, and
    each line of a block that can be one."""
    if not defines_program(node):
        return
    pending = [node.children[1]]
    while pending:
        block = pending.pop()
        yield block
        pending.extend(line for line in lines(block) if block_name(line) is not None)
