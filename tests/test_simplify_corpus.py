"""Check Simplify idempotence and print round-trips on examples from the corpus.

`test_expr_library.py` parses the entire library. Here we exercise operators
at each arity, with named examples for integration and summation.
Simplifying those definitions in isolation asks the engine to solve the general
problem with every argument symbolic, even for functions only used at integers.

Read back every answer under the default settings and selected examples
under the other notations and bases. The tests in `test_answer_round_trip.py` supply
additional answer forms.
"""

from __future__ import annotations

import re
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


def _operator(node: Node) -> object:
    """Distinguish functions, treating literal values and variable names alike."""
    if node.kind in (Kind.NUMBER, Kind.NAME, Kind.FUNDEF):
        return node.kind
    if node.kind in (Kind.CALL, Kind.APPLY, Kind.FUNCPOW):
        return node.kind, node.children[0].value
    return node.kind, node.value


# The outer operator misses these interactions inside definitions. Include
# each by name. Different editions give CHEBYCHEV_T and GEGENBAUER_C
# as derivatives or sums, and PARTS by recursion or a sum.
DEFINITIONS = {
    # Definite integrals and series with symbolic bounds or parameters.
    "ARC_LENGTH", "BESSEL_J", "BESSEL_J_SERIES", "BESSEL_K", "E1", "ELLIPTIC_PI",
    "EN", "FRESNEL_S", "FRESNEL_S_SERIES", "HYPERGEOMETRIC_DISTRIBUTION",
    "P_FACTOR_1", "PARTS",
    # Factorials and radicals inside derivatives and conditional formulas.
    "CHEBYCHEV_T", "GEGENBAUER_C", "F_0M", "F_09", "F_0Q", "F_3A", "JN_X",
    # Bound variables, vector arithmetic and products over subscripts.
    "BESSEL_J3", "CI_T", "COFACTOR", "EXACT_EIGENVECTOR", "IMP_TANGENT",
    "LIN1_DIFFERENCE", "LIN2_BV_AUX3", "NEW_ROW", "NV", "RIEM2", "sGnp",
    # Nested calls, conditions and omitted arguments in equation solvers.
    "BES_RATIO_6", "ELIMINATE_1", "FIT_", "FREE", "ODE_PARAMETRIC_2",
    "SINGULAR_1", "UNK", "fFctr",
}


def _representatives(cases: list[Case]) -> list[Case]:
    """Keep the first line of each shape, in corpus order for stable test ids."""
    seen: set[object] = set()
    kept: list[Case] = []
    for case in cases:
        group, text, state = case
        try:
            node = parse_expression(text, state).node
        except DeriveSyntaxError:
            # The parser corpus already checks the error and its offset.
            continue
        head = _FUNCTION_HEAD.match(text)
        # Keep the unsettled answers and the assignment that clears a name
        # used in the definition that follows it.
        if text.startswith(UNSETTLED) or text == "[a:=,X(r):=a/Y(r)]":
            shape = text
        elif head and head[1] in DEFINITIONS:
            shape = head[1], "SUM(" in text
        elif group != "parser-cases" and head and re.search(
            r"\b(INT|SUM|PRODUCT)\(", text
        ):
            continue
        else:
            # Classify definitions by the body's operator and arity.
            body = node.children[-1] if node.kind is Kind.FUNDEF else node
            shape = node.kind, _operator(body), len(body.children)
        if shape in seen:
            continue
        seen.add(shape)
        kept.append(case)
    return kept


CASES = _representatives(
    [(group, text, state) for group in sorted(GROUPS) for text, state in GROUPS[group]]
)


# In decimal notation, check roots that can join under the radical and
# symbolic exponents that must stay outside it. Also cover series and vectors.
ALL_NOTATIONS = ("CHEBYCHEV_T(", "GEGENBAUER_C(", "BESSEL_J_SERIES(", "NV(")


@pytest.mark.parametrize(
    ("text", "state"),
    [(text, state) for _, text, state in CASES],
    ids=[f"{group}: {text[:60]}" for group, text, _ in CASES],
)
def test_a_shipped_expression_settles(text: str, state: ParseState) -> None:
    read = read_as_entered(text, state)
    assert read is not None
    node, session = read
    context = Context(withdrawn=session.withdrawn)
    once = simplify(node, context, session)
    assert _settles(once, context, session) is not text.startswith(UNSETTLED)
    answer_reads_back(once, session, EXACT)
    if text.startswith(ALL_NOTATIONS):
        for setting, context in SETTINGS.items():
            if context is EXACT:
                continue
            try:
                line_reads_back(text, state, context)
            except AssertionError as failure:
                failure.add_note(f"under the {setting} settings")
                raise


def test_the_named_examples_are_in_the_selection() -> None:
    names = {m[1] for _, text, _ in CASES if (m := _FUNCTION_HEAD.match(text))}
    assert DEFINITIONS <= names
    # Ensures every `UNSETTLED` name is actually run. Being in the corpus isn't enough,
    # since a line can be dropped as a duplicate shape.
    for name in UNSETTLED:
        assert any(text.startswith(name) for _, text, _ in CASES), name
