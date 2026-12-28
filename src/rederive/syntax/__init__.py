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
from rederive.syntax.lexer import Lexer, is_name, name_prefix, numeral_value
from rederive.syntax.names import PARSING_SETTINGS
from rederive.syntax.parser import MAX_DEPTH, MAX_TREE_DEPTH, Parser
from rederive.syntax.source import Source
from rederive.syntax.state import (
    CaseMode,
    ClearWhat,
    Declaration,
    DomainDeclaration,
    FunctionDeclaration,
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
    "name_prefix",
    "numeral_value",
    "parse_expression",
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

    Used by the Author line. For files, use `Source.from_file` and `source_lines`, which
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
    parser = Parser(Lexer(source, state), entries, typed)
    node = parser.parse()
    # Only labels can make a tree deeper than its text is long.
    if (2 * len(text) >= MAX_DEPTH or parser.referred) and _too_deep(node, state):
        raise parser.too_deep(0)
    declarations = tuple(parser.declarations)
    if not parser.referred:
        return ParseResult(node, declarations, source)
    text, node = written(node)
    return ParseResult(node, declarations, Source.from_line(text))


def source_lines(source: Source) -> Iterator[tuple[int, int]]:
    """Yield the span in `source.text` of each expression in a prepared file.

    Read one line at a time so that each line's declarations and changes
    of input mode are in effect when the next one is parsed.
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
    try:
        Parser(Lexer(source, state)).parse()
    except DeriveSyntaxError as error:
        return error.message == NESTED_TOO_DEEPLY
    return False
