"""The Simplify invariants (print round-trip and idempotence) over the whole corpus.

The mathematics is tested by inline cases in `test_simplify.py`, `test_calculus.py`,
`test_matrices.py`, `test_logic.py`, `test_approximate.py` and `test_functions.py`. This
is a safety net beneath them: every line of `corpus/` (Derive's utility files, demo
scripts and the parser's cases, about three thousand lines) is simplified, printed,
parsed back and simplified again. It catches breakage no inline case covers. A failing
line is a starting point, not a diagnosis; the fix is usually a new inline case in the
relevant file, then the code to pass it.

An answer is computed here once, so what else is asked of it is asked here too: that its
text reads back as its tree (see `reading_back.py`), which `test_answer_round_trip.py`
asks of a sample of the corpus under further settings. The sampled lines are answered
under those settings here as well, where the costly parts of an answer, its integrals,
are computed once for all of them (the engine remembers an integral for the rest of the
process; `INCOMPLETE_GAMMA`'s takes most of a minute).

It takes about twenty seconds across all cores (the rest of the suite takes
twenty-five) and runs by default, since skipping it would give green runs that never
checked.

Cases are per expression, not per file: costs range from a microsecond to ten seconds,
and per-file cases would leave one worker stuck on the hypergeometric integrals while
others idle.

Expressions are deduplicated by shape (see `_shape`): names and numbers are dropped and
only the first nine nodes are considered. For example, the six `FUN.MTH` definitions of
the form `<coefficient>*DIF(z^(a-1)*..., z, ...)` are one case, and the forty-four
`<unit>:=<n>*<unit>` definitions another. This drops eleven hundred of the twenty-seven
hundred lines and nearly a third of the run time.

The trade-off is real: lines of one shape are different expressions (the kept case may
have `LN(1 - z)` where a dropped one had `ASIN(SQRT(z))`), so a bug only the dropped one
would hit goes unnoticed. The loss is limited because shapes keep function names
(`SIN(x)` and `COS(x)` differ), and because nine nodes was chosen as the coarsest cut
at which no shape mixes lines that settle with lines that don't. `test_expr_library.py`
still parses every line.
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
#: arguments, where family members differ. It is tuned against the full corpus as the
#: smallest value at which no shape mixes settling and unsettling lines. At eight,
#: Kummer's function joins `BESSEL_Y_SERIES`, which doesn't settle, and Derive's two-line
#: ODE solvers join `LIN2_CCF_HOM`, which doesn't either.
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


def _representatives(cases: list[Case]) -> list[Case]:
    """Keep the first line of each shape in `cases`, dropping the rest.

    This drops eleven hundred of twenty-seven hundred lines and nearly a third of the
    work, mostly from `FUN.MTH`'s hypergeometric definitions, where forty duplicates
    took half a minute. Every shape is still run, so the expensive one-of-a-kind lines
    (`F_2L`'s integral, `HYP_AUX`, `PSI`, `BESSEL_Y_SERIES`) still cost what they did.

    A line the parser rejects has no shape, so it is keyed by its text.

    Keeping the first of each shape in `cases` order keeps test ids stable between
    runs.
    """
    seen: set[object] = set()
    kept: list[Case] = []
    for case in cases:
        _, text, state = case
        try:
            shape: object = _shape(parse_expression(text, state).node)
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


#: Every how many corpus lines one is taken for `SAMPLE`.
_EVERY = 12

#: The lines whose answers are read back under every one of `SETTINGS`, where the
#: other lines' are under the default ones only: a sample, which keeps the run to a
#: few seconds.
SAMPLE = [line for group in GROUPS.values() for line in group][::_EVERY]


Line = tuple[str, ParseState]


def _sampled(cases: list[Case]) -> tuple[list[list[ParseState]], list[Line]]:
    """Which test answers each line of `SAMPLE` under every setting: for each of
    `cases`, the states of the sampled lines its test answers, and then the sampled
    lines that are left to `test_answer_round_trip.py`.

    A sampled line is answered by the test of the case it is. One that is no case (its
    shape is another line's) is answered by the test of the first case with its text,
    if there is one: a line that two files share has the same integrals in both, and
    the engine remembers them only within one process.
    """
    own = {id(state): index for index, (_, _, state) in enumerate(cases)}
    first: dict[str, int] = {}
    for index, (_, text, _) in enumerate(cases):
        first.setdefault(text, index)
    answered: list[list[ParseState]] = [[] for _ in cases]
    left = []
    for text, state in SAMPLE:
        index = own.get(id(state), first.get(text))
        if index is None:
            left.append((text, state))
        else:
            answered[index].append(state)
    return answered, left


_SAMPLED, SAMPLE_LEFT = _sampled(CASES)


@pytest.mark.parametrize(
    ("group", "text", "state", "sampled"),
    [(*case, states) for case, states in zip(CASES, _SAMPLED, strict=True)],
    ids=[f"{group}: {text[:60]}" for group, text, _ in CASES],
)
def test_a_shipped_expression_settles(
    group: str, text: str, state: ParseState, sampled: list[ParseState]
) -> None:
    """Both invariants for one expression, plus that Simplify never raises and that
    the answer reads back as its tree.

    Exceptions aren't caught, so Simplify raising on a parsed line fails with its
    traceback. A line the parser rejects has no answer and counts as settled;
    `test_expr_library.py` covers those.

    `sampled` are the states of the lines of this text in `SAMPLE` (see `_sampled`),
    each answered under every setting and read back. The case's own answer under the
    default settings is the one computed for the invariants.
    """
    read = read_as_entered(text, state)
    if read is None:
        assert not text.startswith(UNSETTLED)
    else:
        node, session = read
        context = Context(withdrawn=session.withdrawn)
        once = simplify(node, context, session)
        assert _settles(once, context, session) is not text.startswith(UNSETTLED)
        answer_reads_back(once, session, EXACT)
    for line in sampled:
        for setting, context in SETTINGS.items():
            if line is state and context is EXACT:
                continue
            try:
                line_reads_back(text, line, context)
            except AssertionError as failure:
                failure.add_note(f"under the {setting} settings")
                raise


def test_the_record_of_unsettled_expressions_is_current() -> None:
    # Ensures every `UNSETTLED` name is actually run. Being in the corpus isn't enough,
    # since a line can be dropped as a duplicate shape.
    for name in UNSETTLED:
        assert any(text.startswith(name) for _, text, _ in CASES), name
