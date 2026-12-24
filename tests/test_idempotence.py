"""Check that Simplify's answers are fixed points of Simplify, across the whole suite.

`test_simplify.py` checks this for the cases of `EVERY_CASE` that this module doesn't
reach, those stated with a context. This module checks that the expected text of every
default-context `simp(text) == expected` in the suite simplifies to itself, whether in a
parametrized list or an inline assert, across `test_simplify.py`, `test_calculus.py`,
`test_matrices.py`, `test_logic.py`, `test_approximate.py`, `test_functions.py`,
`test_integrate.py` and `test_manual.py`.
Expected values are written by hand, and a form the engine wouldn't keep is one it could
never have produced.

Where a case passes, its answer is the expected text, so checking the expected text is
enough. Answers are simplified a second time only for cases their files mark as failing
(`NEVER_TO_HOLD` and `NOT_YET_HELD` in `test_manual.py`, and the strict xfails in
`test_functions.py`), since their answers differ from the expected text. Doing it for
every case would just simplify every input twice.

An expected text is simplified once, however many cases expect it, and not at all
where a case's own test has done it: a passing case whose input is its expected text
(an integral that stands, say, which can take many seconds to stand) shows there that
the text simplifies to itself.

The pairs are parsed from the files' source rather than imported, so new cases are
covered without being listed twice. The failing-case lists are imported, so a case
removed from them is checked again here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rederive.engine.computing import Context, simplify
from rederive.syntax import FunctionDeclaration, ParseState, parse_expression

import test_functions
import test_manual

_HERE = Path(__file__).parent
_SOURCES = (
    "test_simplify.py",
    "test_calculus.py",
    "test_matrices.py",
    "test_logic.py",
    "test_approximate.py",
    "test_functions.py",
    "test_integrate.py",
    "test_manual.py",
)

#: A default-context case: input, expected text, the functions declared when parsing
#: the input, and the id of the test that states it.
Pair = tuple[str, str, tuple[str, ...], str]


def _is_text(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _simp_calls(node: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "simp"
    ]


def _declared_in(function: ast.FunctionDef) -> dict[str, tuple[str, ...]]:
    """Map each variable a test assigns from `declaring(...)` to the declared names."""
    found = {}
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "declaring"
            and all(_is_text(argument) for argument in node.value.args)
        ):
            found[node.targets[0].id] = tuple(arg.value for arg in node.value.args)
    return found


def _functions_read_with(
    call: ast.Call, declared: dict[str, tuple[str, ...]]
) -> tuple[str, ...] | None:
    """The functions declared for a single-literal `simp` call, or None if it is given
    a context or a state not built by `declaring`."""
    if len(call.args) != 1 or not _is_text(call.args[0]):
        return None
    if not call.keywords:
        return ()
    if len(call.keywords) == 1 and call.keywords[0].arg == "state":
        value = call.keywords[0].value
        if isinstance(value, ast.Name) and value.id in declared:
            return declared[value.id]
    return None


def _parameters(decorator: ast.Call) -> list[str]:
    """The parameter names a `parametrize` decorator gives, where it spells them out."""
    names = decorator.args[0] if decorator.args else None
    if _is_text(names):
        return [name.strip() for name in names.value.split(",")]
    if isinstance(names, ast.Tuple | ast.List) and all(map(_is_text, names.elts)):
        return [name.value for name in names.elts]
    return []


def _asserts(function: ast.FunctionDef, text: str, expected: str) -> bool:
    """Whether a test asserts, in a statement of its own that every run reaches, that
    `simp` of its parameter `text` is its parameter `expected`."""
    for statement in function.body:
        if not (isinstance(statement, ast.Assert) and _compares(statement.test)):
            continue
        operands = (*statement.test.left.args, *statement.test.comparators)
        if [getattr(operand, "id", None) for operand in operands] == [text, expected]:
            return True
    return False


def _compares(test: ast.expr) -> bool:
    """Whether `test` is `simp(...) == ...`, `simp` being given the text alone or with
    a state."""
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Call)
        and getattr(test.left.func, "id", None) == "simp"
        and len(test.left.args) == 1
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
    )


def _pairs_in(path: Path) -> tuple[list[Pair], set[Pair]]:
    """The default-context cases stated in one test file, and those of them that their
    own test is seen to assert.

    A list counts if a parametrized test consumes it and calls `simp` with just the
    text; an inline assert counts if it compares `simp` of a literal with a literal.
    Inline asserts may pass a state built by `declaring` in the same test. List cases
    get pytest's id (test name plus the `ids=str` of both texts); inline asserts get
    just the test name.

    A case is seen to be asserted where a statement of the test itself, which every
    run of it reaches, asserts that `simp` of the text is the expected text: an inline
    assert that is such a statement, and a list case whose test asserts so of its two
    parameters. Anywhere else (an assert under a condition, an answer held in a
    variable first) the case counts as stated only.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consumed: dict[str, str] = {}
    asserting: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        calls = _simp_calls(node)
        if not calls or any(len(call.args) != 1 or call.keywords for call in calls):
            continue
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                lists = [
                    argument.id
                    for argument in decorator.args
                    if isinstance(argument, ast.Name)
                ]
                consumed.update((name, node.name) for name in lists)
                parameters = _parameters(decorator)
                if len(parameters) == 2 and _asserts(node, *parameters):
                    asserting.update(lists)
    pairs = []
    asserted = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.List)):
            continue
        names = [getattr(target, "id", None) for target in node.targets]
        tests = [consumed[name] for name in names if name in consumed]
        if not tests:
            continue
        for element in node.value.elts:
            if (
                isinstance(element, ast.Tuple)
                and len(element.elts) == 2
                and all(_is_text(part) for part in element.elts)
            ):
                text, expected = (part.value for part in element.elts)
                pairs.append((text, expected, (), f"{tests[0]}[{text}-{expected}]"))
                if asserting.issuperset(names):
                    asserted.add(pairs[-1])
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        declared = _declared_in(function)
        for node in ast.walk(function):
            if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)):
                continue
            left = node.test.left
            if not (
                isinstance(left, ast.Call)
                and getattr(left.func, "id", None) == "simp"
                and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Eq)
                and _is_text(node.test.comparators[0])
            ):
                continue
            functions = _functions_read_with(left, declared)
            if functions is not None:
                expected = node.test.comparators[0].value
                pairs.append((left.args[0].value, expected, functions, function.name))
                if any(node is statement for statement in function.body):
                    asserted.add(pairs[-1])
    return pairs, asserted


#: The cases each file states, and those of them its tests are seen to assert.
_STATED = {name: _pairs_in(_HERE / name) for name in _SOURCES}


def _every_pair() -> list[Pair]:
    seen: dict[tuple[str, str, tuple[str, ...]], Pair] = {}
    for pairs, _ in _STATED.values():
        for pair in pairs:
            seen.setdefault(pair[:3], pair)
    return list(seen.values())


EVERY_PAIR = _every_pair()


def _unheld(pair: Pair) -> bool:
    """Whether the case's own test expects it to fail, so its answer differs from the
    expected text and needs checking separately."""
    text, _, _, test_id = pair
    return (
        test_id in test_manual.NEVER_TO_HOLD
        or test_id in test_manual.NOT_YET_HELD
        or text in test_functions.INDICATOR_AND_NORMAL_NOT_HELD
    )


#: Cases whose own tests say the answer is not the expected text.
UNHELD_PAIRS = [pair for pair in EVERY_PAIR if _unheld(pair)]

#: An expected text and the functions declared when it is read.
Answer = tuple[str, tuple[str, ...]]

#: The files whose `simp` simplifies under the default context, as `simp` does here.
#: `test_manual.py` simplifies at the manual's digits.
_DEFAULT_SOURCES = tuple(name for name in _SOURCES if name != "test_manual.py")

#: The expected texts a passing case has as its input: its own test simplifies the text
#: under the default context, with the same functions declared, and finds it unchanged.
#: Only a case its test is seen to assert counts (see `_pairs_in`).
STANDING: set[Answer] = {
    (expected, functions)
    for name in _DEFAULT_SOURCES
    for text, expected, functions, test_id in _STATED[name][1]
    if text == expected and not _unheld((text, expected, functions, test_id))
}


def _every_answer() -> dict[Answer, list[str]]:
    """The expected texts to simplify here, each with the inputs of the cases that
    expect it."""
    inputs: dict[Answer, list[str]] = {}
    for text, expected, functions, _ in EVERY_PAIR:
        if (expected, functions) not in STANDING:
            inputs.setdefault((expected, functions), []).append(text)
    return inputs


EVERY_ANSWER = _every_answer()

_TRUTH_TABLE = "TRUTH_TABLE(p, q, p AND q, p OR q, p XOR q, p IMP q)"

#: Inputs whose answer changes on a second Simplify, mapped to the reason.
SETTLES_LATER = {
    _TRUTH_TABLE: (
        "a heading is simplified once the table is a matrix on the worksheet, which "
        "the original does too: p XOR q reads back as NOT p AND q OR p AND NOT q"
    ),
    "TRUTH_TABLE(p, q, p IFF q)": "as for the table above: p IFF q is simplified too",
    "TRUTH_TABLE(a, b, a IFF b)": "as for the tables above",
    "TRUTH_TABLE(a, b, NOT(a AND b), NOT(a) OR NOT(b))": "as for the tables above",
    "TRUTH_TABLE(p, q, p AND q, p OR q, p XOR q, p IMP q, p IFF q)": (
        "as for the tables above"
    ),
    "FACTOR(x^2 - 5*x + 7, Complex)": (
        "a factorization keeps the command's form, as FACTOR(12) is 2^2*3; read back it "
        "is a product, and Simplify multiplies the factors holding #i together"
    ),
    "2*FACTOR(x^2 - 5*x + 7, Complex)": "as for the factorization above",
}

#: Further expected texts that don't simplify to themselves, mapped to the reason. These
#: are the manual's printed spellings that `test_manual.py` lists in `NEVER_TO_HOLD`
#: and `NOT_YET_HELD`.
_BARS = "the manual's bars; the writer spells every absolute value ABS"
MANUAL_SPELLINGS = {
    "|x - y|/2 + (x + y)/2": _BARS,
    "(x + y)/2 - |x - y|/2": _BARS,
    "|m*n|/GCD(n, m)": _BARS,
    "|x|": _BARS,
    "(ERF(SQRT(2)*z/(2*s) - SQRT(2)*m/(2*s)) + 1)/2": (
        "the manual's preserved quotient, which sympy distributes"
    ),
    "1.732050807": "an approximation read back is the rational it prints as",
    "(2 - w)*(b - w) - 3*a": "the manual's factor order, which sympy sorts",
    "[3*(x + y)]": "the manual's undistributed coefficient, which sympy distributes",
}


#: Expected texts in which an `APPROX` call inside an exact answer has its approximation
#: written in digits, mapped to the reason.
SHOWN_APPROXIMATIONS = {
    expected: "an approximation read back is the rational its digits write"
    for text, expected, _, _ in EVERY_PAIR
    if "APPROX(" in text and "." in expected
}


#: Expected texts that don't simplify to themselves because Derive's printed spelling
#: contradicts a rule it follows elsewhere, mapped to the reason. `test_functions.py`
#: marks the same cases as failing.
CONFLICTING_SPELLINGS = {
    "1/2 - ERF(SQRT(2)*m/(2*s) - SQRT(2)*z/(2*s))/2": (
        "Derive's (ERF(...) + 1)/2 contradicts its semi-fraction rule elsewhere, "
        "(x + 1)^2/y + z -> (x^2 + 2*x + y*z + 1)/y"
    ),
}


def _reason(answer: Answer, inputs: list[str]) -> str | None:
    """Why the expected text `answer`, expected of `inputs`, doesn't simplify to
    itself, or None if it does."""
    settling = [SETTLES_LATER[text] for text in inputs if text in SETTLES_LATER]
    spellings = MANUAL_SPELLINGS | CONFLICTING_SPELLINGS | SHOWN_APPROXIMATIONS
    return settling[0] if settling else spellings.get(answer[0])


#: The expected texts shown to simplify to themselves: by the test below, where it is
#: not expected to fail, or by the test of a case that has the text as its input.
#: `test_simplify.py` leaves these to this module.
SETTLED: set[Answer] = STANDING | {
    answer for answer, inputs in EVERY_ANSWER.items() if _reason(answer, inputs) is None
}


def simp(text: str, functions: tuple[str, ...] = ()) -> str:
    state = ParseState()
    for name in functions:
        state.declare(FunctionDeclaration(name))
    return simplify(parse_expression(text, state).node, Context(), state).text


def _expected_to_fail(reason: str | None):
    return pytest.mark.xfail(reason=reason, strict=True) if reason else ()


def _marked_pairs(pairs: list[Pair], inputs: dict[str, str]) -> list:
    return [
        pytest.param(text, expected, functions, marks=_expected_to_fail(inputs.get(text)))
        for text, expected, functions, _ in pairs
    ]


def _marked_answers(answers: dict[Answer, list[str]]) -> list:
    """A case for each of `answers`, expected to fail where there is a reason."""
    return [
        pytest.param(*answer, marks=_expected_to_fail(_reason(answer, inputs)))
        for answer, inputs in answers.items()
    ]


def test_the_pairs_are_found():
    """The collection finds cases: an empty list would pass everything below, and the
    failing-case lists are matched against the collected ids."""
    assert len(EVERY_PAIR) > 500
    assert len(UNHELD_PAIRS) > 5
    assert len(EVERY_ANSWER) > 500


@pytest.mark.parametrize(
    ("text", "expected", "functions"),
    _marked_pairs(UNHELD_PAIRS, SETTLES_LATER),
    ids=str,
)
def test_simplifying_an_unheld_answer_again_changes_nothing(text, expected, functions):
    once = simp(text, functions)
    assert simp(once, functions) == once


@pytest.mark.parametrize(
    ("expected", "functions"), _marked_answers(EVERY_ANSWER), ids=str
)
def test_an_expected_answer_simplifies_to_itself(expected, functions):
    assert simp(expected, functions) == expected


@pytest.mark.parametrize(
    ("text", "functions"),
    [answer for answer, inputs in EVERY_ANSWER.items() if _reason(answer, inputs)],
    ids=str,
)
def test_a_presentation_entered_as_a_value_reaches_a_fixed_point(text, functions):
    """The manual, a form command or a decimal display can supply text
    that Simplify would change. Once entered as an ordinary expression,
    every such spelling has the same obligation as any other input.
    """
    value = simp(text, functions)
    assert simp(value, functions) == value
