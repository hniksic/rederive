"""Check Simplify idempotence and print round-trips on examples from the corpus.

`test_expr_library.py` parses the entire library. Here we keep one line per shape
(see `_shape`), and a selection of definitions involving integration and summation.
Simplifying those definitions in isolation asks the engine to solve the general
problem with every argument symbolic, even for functions only used at integers.

Read back every answer under the default settings and a sample in other notations
and bases. The tests in `test_answer_round_trip.py` supply additional answer forms.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import replace
from pathlib import Path

import expr_cases
import pytest
from reading_back import (
    EXACT,
    SETTINGS,
    answer_reads_back,
    line_reads_back,
    read_as_entered,
)

from rederive import library
from rederive.engine.computing import (
    Context,
    Result,
    authored_conditionals,
    from_sympy,
    simplify,
    to_sympy,
)
from rederive.model.expr import Kind, Node
from rederive.syntax import (
    DeriveSyntaxError,
    FunctionDeclaration,
    InputMode,
    ParseState,
    parse_expression,
)

CORPUS = Path(__file__).parent / "corpus"

#: The head of a line that defines a function, `NAME(p1, p2) :=`.
_FUNCTION_HEAD = re.compile(r"([^\W\d]\w*\??)\s*\(([^()]*)\)\s*:=")

#: Names of expressions that settle only on a second Simplify. The list must be exact:
#: one that starts settling fails just like one that stops, so the list stays accurate.
#:
#: - The approximated arguments of a function the line does not define (its file comes
#:   with the demonstration) are exact again when simplified once more.
#: - A quote's held value is an ordinary expression once it is the answer.
UNSETTLED: tuple[str, ...] = (
    "APPROX(CALL_PRICE(",
    "APPROX(STD_DEV(",
    "'(2+3)",
)


def _library() -> dict[str, list[tuple[str, ParseState]]]:
    """The shipped utility file lines, grouped by their `##` header.

    Every line is parsed with a state of its own, as a line of a file: in Word mode,
    with the functions the file defines known. The files define their own names, so the
    pre-defined library is withdrawn: a line of `BESSEL.MTH` calls the file's
    `BESSEL_J`, which the replay does not define, not the library's.
    """
    groups: dict[str, list[str]] = {}
    current: list[str] = []
    for line in (CORPUS / "library-expressions.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("##"):
            current = groups.setdefault(line[2:].strip(), [])
        elif line.strip() and not line.startswith("#"):
            current.append(line)
    states = {group: _file_state(lines) for group, lines in groups.items()}
    return {
        group: [(line, _copy(states[group])) for line in lines]
        for group, lines in groups.items()
    }


def _copy(state: ParseState) -> ParseState:
    return replace(
        state, functions=dict(state.functions), variables=dict(state.variables)
    )


def _file_state(lines: list[str]) -> ParseState:
    """A state that knows the functions `lines` define, as a file is read."""
    state = ParseState(input_mode=InputMode.WORD, withdrawn=library.NAMES)
    for line in lines:
        head = _FUNCTION_HEAD.match(line)
        if head is not None:
            parameters = tuple(filter(None, map(str.strip, head[2].split(","))))
            state.declare(FunctionDeclaration(head[1], parameters, has_body=True))
    return state


def _parser_cases() -> list[tuple[str, ParseState]]:
    """The conformance corpus, read with the same loader as `test_expr_corpus.py`.

    The format has directives, group headers and comments besides expressions, and some
    cases themselves start with `#` (as in `#e` and `#i`), so it is best parsed in one
    place.

    Each case gets the state its `[state:]` and `[declared:]` directives set, since
    parsing depends on them: `gh(1,2)` is a call only if `GH` is declared, and `lhs-rhs`
    is a subtraction only in Sensitive case mode. The input base is reset to ten because
    output is always decimal: under `InputBase=16`, `2A` is 42, prints as `42`, and
    reads back as 66. That's a notation issue, not a Simplify one.
    """
    cases: list[tuple[str, ParseState]] = []
    for case in expr_cases.load():
        state = case.state()
        state.input_base = 10
        cases.append((case.text, state))
    return cases


def _groups() -> dict[str, list[tuple[str, ParseState]]]:
    groups = dict(_library())
    groups["parser-cases"] = _parser_cases()
    return groups


GROUPS = _groups()


def _settles(once: Result, context: Context, state: ParseState) -> bool:
    """Whether the answer `once`, computed under `context` in a session of `state`, is
    a stable form.

    The answer must simplify to itself. Conversion through an evaluated
    SymPy object can distribute the scale of a bracket, as in 2*(x+1)/y.
    Require that conversion to have its own stable spelling and that
    simplifying either spelling give the original worksheet result.
    The separate answer_reads_back check compares the actual worksheet
    text with the stored tree, including authored conditionals.
    """
    if simplify(once.node, context, state).text != once.text:
        return False

    def raw(node: Node) -> Result:
        authored = authored_conditionals(node, context)
        return from_sympy(to_sympy(node, context), context, authored)

    printed = raw(once.node)
    if printed.text == once.text:
        return True
    return (
        raw(printed.node).text == printed.text
        and simplify(printed.node, context, state).text == once.text
    )


Case = tuple[str, str, ParseState]

#: Leaf kinds whose values a shape ignores. Variables, numbers and parameter names are
#: mostly what distinguishes lines of one family.
ANONYMOUS = (Kind.NUMBER, Kind.NAME)

#: Kinds whose operands are treated as an unordered set. `2*SQRT(pi)*c!/d*DIF(u)` and
#: `-c!/d*DIF(u)` differ only in factor order and count, so they get one shape.
COMMUTATIVE = (Kind.SUM, Kind.PRODUCT, Kind.AND, Kind.OR, Kind.XOR)

#: Kinds whose first child is the function, not an argument. The function name is the
#: one leaf a shape keeps, since different functions take different paths through the
#: engine: `SIN(x)` and `LN(x)` are two shapes.
APPLICATIONS = (Kind.CALL, Kind.APPLY, Kind.FUNCPOW)

#: How many nodes, breadth first, a shape covers. Nine reaches a definition's outline
#: (header, body operator, and the body's terms or factors) and stops above the
#: arguments, where family members differ.
OUTLINE = 9


def _outline(node: Node) -> tuple[object, ...]:
    """`node`'s structure as nested `(tag, operands)` tuples.

    Drops names and numbers, offsets and `surface` spellings. A definition's own name
    is dropped too, so `F_1A(a,b,c,z):=` and `F_1B(a,b,c,z):=` match, and so is a
    leading minus, which is just a coefficient.

    Keeps the operators, function names, nesting and operand counts; for commutative
    kinds, the set of distinct operands, ignoring order and repeats.
    """
    if node.kind in ANONYMOUS:
        return ((node.kind,), ())
    if node.kind is Kind.UNOP and node.value == "-":
        return _outline(node.children[0])
    children = node.children
    tag: tuple[object, ...] = (node.kind, node.value)
    if node.kind is Kind.FUNDEF:
        tag = (node.kind,)
    elif node.kind in APPLICATIONS and children and children[0].kind is Kind.NAME:
        tag = (node.kind, children[0].value)
        children = children[1:]
    operands = [_outline(child) for child in children]
    if node.kind in COMMUTATIVE:
        return ((node.kind,), tuple(sorted(set(operands), key=repr)))
    return (tag, tuple(operands))


def _shape(node: Node) -> tuple[object, ...]:
    """`node`'s outline truncated to its first `OUTLINE` nodes, breadth first.

    Breadth first, so a shape covers the top of the expression rather than its left
    edge; truncated by node count rather than depth, so small expressions are captured
    exactly.

    A level-order list of tags with child counts determines the tree prefix, so two
    expressions with equal tuples share exactly their first nine nodes.
    """
    order: list[object] = []
    queue = deque([_outline(node)])
    while queue and len(order) < OUTLINE:
        tag, operands = queue.popleft()
        order.append((tag, len(operands)))
        queue.extend(operands)
    return tuple(order)


# Finite and improper integrals, exponential and hypergeometric series,
# sums with symbolic bounds, and nested sums and products over subscripts.
CALCULUS = {
    "ARC_LENGTH", "BESSEL_J", "BESSEL_K", "ELLIPTIC_PI", "EN", "FRESNEL_S", "P_FACTOR_1",
    "BESSEL_J_SERIES", "CHEBYCHEV_T", "E1", "EI", "F_03", "F_0M", "FRESNEL_S_SERIES",
    "HYPERGEOMETRIC_DISTRIBUTION", "LIN1_DIFFERENCE", "PARTS", "SINGULAR_1",
    "BESSEL_J3", "CI_T", "EXACT_EIGENVECTOR", "IP_T", "NEW_ROW", "NV", "sGnp",
}


def _representatives(cases: list[Case]) -> list[Case]:
    """Keep the first line of each shape, in corpus order for stable test ids."""
    seen: set[object] = set()
    kept: list[Case] = []
    for case in cases:
        group, text, state = case
        head = _FUNCTION_HEAD.match(text)
        if group != "parser-cases" and head and re.search(r"\b(INT|SUM|PRODUCT)\(", text):
            if head[1] not in CALCULUS:
                continue
            # The same definition can occur in several editions of Derive.
            shape: object = ("calculus", head[1])
        else:
            try:
                shape = _shape(parse_expression(text, state).node)
            except DeriveSyntaxError:
                shape = ("unparsed", text)
        if shape in seen:
            continue
        seen.add(shape)
        kept.append(case)
    return kept


CASES = _representatives(
    [(group, text, state) for group in sorted(GROUPS) for text, state in GROUPS[group]]
)


# Include the radical in the derivative formula for CHEBYCHEV_T under
# every notation. Its roots can join when the answer is converted again.
@pytest.mark.parametrize(
    ("text", "state", "sampled"),
    [
        (text, state, i % 12 == 0 or text.startswith("CHEBYCHEV_T("))
        for i, (_, text, state) in enumerate(CASES)
    ],
    ids=[f"{group}: {text[:60]}" for group, text, _ in CASES],
)
def test_a_shipped_expression_settles(
    text: str, state: ParseState, sampled: bool
) -> None:
    read = read_as_entered(text, state)
    if read is None:
        assert not text.startswith(UNSETTLED)
    else:
        node, session = read
        context = Context(withdrawn=session.withdrawn)
        once = simplify(node, context, session)
        assert _settles(once, context, session) is not text.startswith(UNSETTLED)
        answer_reads_back(once, session, EXACT)
    if sampled:
        for setting, context in SETTINGS.items():
            if context is EXACT:
                continue
            try:
                line_reads_back(text, state, context)
            except AssertionError as failure:
                failure.add_note(f"under the {setting} settings")
                raise


def test_the_record_of_unsettled_expressions_is_current() -> None:
    # Ensures every `UNSETTLED` name is actually run. Being in the corpus isn't enough,
    # since a line can be dropped as a duplicate shape.
    for name in UNSETTLED:
        assert any(text.startswith(name) for _, text, _ in CASES), name
