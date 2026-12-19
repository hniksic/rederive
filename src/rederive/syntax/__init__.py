"""Derive expression syntax: parsing text into expression trees, and writing them back.

Code outside this package should import only the names re-exported here.

`write_expression` is the inverse of the parser: what it writes parses back to the same
tree. `write_source` writes a tree as C, Python or Julia, with no such round-trip guarantee.

Parsing does no math: `2+3` yields a sum node, not `5`. Authored expressions stay inert
until the user simplifies them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from rederive.model.expr import Kind, Node, tree_depth
from rederive.syntax.errors import NESTED_TOO_DEEPLY, DeriveSyntaxError
from rederive.syntax.languages import LANGUAGES, Language, write_source
from rederive.syntax.lexer import Lexer, is_name, numeral_value
from rederive.syntax.names import PARSING_SETTINGS
from rederive.syntax.parser import MAX_DEPTH, MAX_TREE_DEPTH, Parser
from rederive.syntax.source import Source
from rederive.syntax.state import (
    CaseMode,
    ClearWhat,
    Declaration,
    DomainDeclaration,
    FunctionDeclaration,
    FunctionInfo,
    InputMode,
    ParseState,
    SettingDeclaration,
    VariableDeclaration,
    VariableInfo,
    reserved,
)
from rederive.syntax.writer import write_expression, written

__all__ = [
    "CaseMode",
    "ClearWhat",
    "Declaration",
    "DeriveSyntaxError",
    "DomainDeclaration",
    "FunctionDeclaration",
    "FunctionInfo",
    "InputMode",
    "Kind",
    "LANGUAGES",
    "Language",
    "Node",
    "PARSING_SETTINGS",
    "ParseResult",
    "ParseState",
    "SettingDeclaration",
    "Source",
    "VariableDeclaration",
    "VariableInfo",
    "is_name",
    "numeral_value",
    "parse_expression",
    "parse_source",
    "reserved",
    "source_lines",
    "write_expression",
    "write_source",
    "written",
]


@dataclass(frozen=True)
class ParseResult:
    """A parsed expression and the declarations it makes.

    `declarations` lists the variable definitions, function definitions and setting
    changes the expression would add to the symbol table. The caller, not the parser,
    applies them.
    """

    node: Node
    declarations: tuple[Declaration, ...]
    source: Source


def parse_expression(
    text: str,
    state: ParseState,
    entries: Callable[[int], Node | None] | None = None,
    typed: bool = False,
) -> ParseResult:
    """Parse exactly one expression, raising DeriveSyntaxError on failure.

    Used by the Author line. For files, use `Source.from_file` and `parse_source`, which
    handle comments and `~` continuations.

    `entries` gives the tree a label `#3` stands for, which replaces it; without it, or
    where it gives None, a label is a syntax error. A line with a label comes back
    written out from its tree, so that the tree's spans index the text.

    With `typed`, `text` is a line the user typed or a file holds, and a numeral in it
    is the number it spells, without zeros after the point that add nothing: `2.50` is
    held as `2.5`, as Derive 6 holds a typed line. The tree a label stands for keeps its
    spellings, whose zeros may be digits of the value behind it (see
    `model.session.Entry.exact`). Without `typed`, every spelling is kept, so that the
    text of an answer reads back as the answer's tree.
    """
    source = Source.from_line(text)
    parser = Parser(Lexer(source, state, 0, len(source.text)), entries, typed)
    result = _parsed(parser, source, state)
    if not parser.referred:
        return result
    text, node = written(result.node)
    return ParseResult(node, result.declarations, Source.from_line(text))


def source_lines(source: Source) -> Iterator[tuple[int, int]]:
    """Yield the span in `source.text` of each expression in a prepared file.

    After comment stripping and `~` splicing, each non-blank line is one expression.
    Callers that must recover from a line that fails to parse iterate the spans
    themselves.
    """
    text = source.text
    start = 0
    while start <= len(text):
        stop = text.find("\n", start)
        if stop < 0:
            stop = len(text)
        if text[start:stop].strip():
            yield start, stop
        if stop >= len(text):
            return
        start = stop + 1


def parse_source(source: Source, state: ParseState) -> Iterator[ParseResult]:
    """Parse a .MTH/.DMO source lazily, one expression at a time.

    Laziness is required: `InputMode := Word` on line 3 changes how line 5 lexes, so the
    caller must apply each result's declarations before pulling the next one.
    """
    for start, stop in source_lines(source):
        yield _parsed(Parser(Lexer(source, state, start, stop)), source, state)


def _parsed(parser: Parser, source: Source, state: ParseState) -> ParseResult:
    """Parse one expression, leaving `state` as it was if the expression doesn't parse.

    A function definition declares its name before its body is parsed, so the body can
    call it. If the line then fails, the name must not stay declared: a later line
    calling it would parse as a call to a function that was never defined.
    """
    tables = state.tables()
    try:
        node = parser.parse()
        # A tree has no more levels than its text has characters, unless a label stands
        # for some of them, so most need no look.
        start = parser.lexer.start
        long = 2 * (parser.lexer.limit - start) >= MAX_DEPTH
        if (long or parser.referred) and _too_deep(node, state):
            raise parser.too_deep(start)
    except DeriveSyntaxError:
        state.restore(tables)
        raise
    return ParseResult(node, tuple(parser.declarations), source)


def _too_deep(node: Node, state: ParseState) -> bool:
    """Whether `node` is too deep to draw and compute, or too deep to read again as the
    writer writes it.

    The writer puts parentheses where none need be typed, `x^(x^2)` for `x^x^2`, so the
    text it saves may nest deeper than the one read, by up to two levels for each level of
    the tree.
    """
    depth = tree_depth(node)
    if 2 * depth <= MAX_DEPTH:
        return False
    if depth > MAX_TREE_DEPTH:
        return True
    source = Source.from_line(write_expression(node))
    tables = state.tables()
    try:
        Parser(Lexer(source, state, 0, len(source.text))).parse()
    except DeriveSyntaxError as error:
        return error.message == NESTED_TOO_DEEPLY
    finally:
        state.restore(tables)
    return False
