"""Shared helpers for tests that check that an answer's text reads back as its tree.

The engine builds an answer's tree from the value it computed and writes the text from
the tree (`from_sympy`). Nothing reads the text back on the way, so reading it back is
the check that the writer and the parser agree on what the engine builds: a worksheet
that is saved, or an answer that is edited, must read back as the tree it was, spans
and all.

`test_answer_round_trip.py` states what is checked and `test_simplify_corpus.py` checks
most of it, on the answers it computes; both need what is here.
"""

from __future__ import annotations

from dataclasses import replace

from rederive.engine.computing import Context, Result, simplify
from rederive.engine.context import Notation
from rederive.model.expr import Kind, Node
from rederive.syntax import (
    DeriveSyntaxError,
    FunctionDeclaration,
    ParseState,
    VariableDeclaration,
    is_name,
    parse_expression,
    reserved,
    write_expression,
)

#: The default settings, under which `test_simplify_corpus.py` computes its answers.
EXACT = Context()

#: The settings that change how an answer is written.
SETTINGS = {
    "exact": EXACT,
    "decimal": Context(notation=Notation.DECIMAL, notation_digits=6),
    "mixed": Context(notation=Notation.MIXED),
    "scientific": Context(notation=Notation.SCIENTIFIC, notation_digits=4),
    "hexadecimal": Context(input_base=16),
}


def _knowing(state: ParseState, node: Node) -> ParseState:
    """A copy of `state` that also knows the names `node` mentions, as the session
    whose answer it is knows them: variables, and functions where they are called."""
    known = replace(
        state, functions=dict(state.functions), variables=dict(state.variables)
    )
    _declare(known, node)
    return known


def _declare(state: ParseState, node: Node) -> None:
    if node.kind is Kind.NAME:
        name = str(node.value)
        if is_name(name) and not reserved(name) and state.resolve(name) is None:
            state.declare(VariableDeclaration(name))
        return
    children = node.children
    if node.kind is Kind.CALL:
        name = str(children[0].value)
        if is_name(name) and state.resolve(name) is None:
            arity = len(children) - 1
            parameters = tuple(f"_{index}" for index in range(arity))
            state.declare(FunctionDeclaration(name, parameters, has_body=False))
        children = children[1:]
    for child in children:
        _declare(state, child)


def has_decimal(node: Node) -> bool:
    """Whether `node` has a decimal in it. A decimal is written in base ten whatever
    the input base, and reads back in the input base, so outside base ten it doesn't
    read back as itself."""
    if node.kind is Kind.NUMBER:
        return "." in str(node.surface or node.value)
    return any(has_decimal(child) for child in node.children)


def reads_back(node: Node, text: str, state: ParseState) -> None:
    """Check that `text` reads as `node` in a session of `state` that knows the names
    in it."""
    known = _knowing(state, node)
    assert parse_expression(text, known).node == node, text


def read_as_entered(
    text: str, original: ParseState, context: Context = EXACT
) -> tuple[Node, ParseState] | None:
    """The tree of the line `text` entered in a session of `original` under `context`,
    and the session's state once the line is entered, or None if the line doesn't read.

    The state is a copy in the context's input base, to which the line's declarations
    are applied before it is simplified, as a session does: `X := ELEMENT(x, 1)`
    declares `X`, and only then is its `x` known to be the same variable. `original`
    is left as it was.
    """
    state = replace(
        original,
        functions=dict(original.functions),
        variables=dict(original.variables),
        input_base=context.input_base,
    )
    try:
        parsed = parse_expression(text, state)
    except DeriveSyntaxError:
        return None
    for declaration in parsed.declarations:
        state.declare(declaration)
    return parsed.node, state


def answer_reads_back(answer: Result, state: ParseState, context: Context) -> None:
    """Check that `answer`, computed under `context` in a session of `state`, reads
    back as its tree, and its exact value as its own."""
    if context.input_base != 10 and has_decimal(answer.node):
        return
    reads_back(answer.node, answer.text, state)
    if answer.value is not None:
        reads_back(answer.value, write_expression(answer.value), state)


def line_reads_back(text: str, original: ParseState, context: Context) -> None:
    """Check that the answer to the line `text`, entered in a session of `original`
    and simplified under `context`, reads back as its tree. A line that doesn't read
    has no answer to check."""
    read = read_as_entered(text, original, context)
    if read is None:
        return
    node, state = read
    answer = simplify(node, replace(context, withdrawn=state.withdrawn), state)
    answer_reads_back(answer, state, context)
