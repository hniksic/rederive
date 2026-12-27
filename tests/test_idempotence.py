"""Check that Simplify leaves its own answers unchanged.

Read literal input and answer pairs from the test sources so a new case needs
only one entry. The original test checks the first Simplify. Here we simplify
each distinct answer once, omitting those already tested as their own input.
Repeating a difficult integral that stays unevaluated can cost several seconds.

A truth table keeps its headings as written and APPROX can display decimals.
When entered as ordinary expressions, the headings simplify and the decimals
become exact rationals. Check stability from that point on.

`test_simplify.py` covers cases with explicit contexts.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from simplifying import declaring, simp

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

#: Input, expected answer and any functions declared when parsing them.
Pair = tuple[str, str, tuple[str, ...]]
Answer = tuple[str, tuple[str, ...]]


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
    Inline asserts may pass a state built by `declaring` in the same test.

    A case is seen to be asserted where a statement of the test itself, which every
    run of it reaches, asserts that `simp` of the text is the expected text: an inline
    assert that is such a statement, and a list case whose test asserts so of its two
    parameters. Anywhere else (an assert under a condition, an answer held in a
    variable first) the case counts as stated only.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consumed: set[str] = set()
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
                consumed.update(lists)
                parameters = _parameters(decorator)
                if len(parameters) == 2 and _asserts(node, *parameters):
                    asserting.update(lists)
    pairs = []
    asserted = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.List)):
            continue
        names = [getattr(target, "id", None) for target in node.targets]
        if consumed.isdisjoint(names):
            continue
        for element in node.value.elts:
            if (
                isinstance(element, ast.Tuple)
                and len(element.elts) == 2
                and all(_is_text(part) for part in element.elts)
            ):
                text, expected = (part.value for part in element.elts)
                pairs.append((text, expected, ()))
                if asserting.issuperset(names):
                    asserted.add(pairs[-1])
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        declared = _declared_in(function)
        for node in ast.walk(function):
            if not (isinstance(node, ast.Assert) and _compares(node.test)):
                continue
            if not _is_text(node.test.comparators[0]):
                continue
            left = node.test.left
            functions = _functions_read_with(left, declared)
            if functions is not None:
                expected = node.test.comparators[0].value
                pairs.append((left.args[0].value, expected, functions))
                if any(node is statement for statement in function.body):
                    asserted.add(pairs[-1])
    return pairs, asserted


#: The cases each file states, and those of them its tests are seen to assert.
_STATED = {name: _pairs_in(_HERE / name) for name in _SOURCES}


#: A case like simp("x") == "x" already checks stability. The manual's
#: sessions run at six digits, so check their answers at default precision too.
ALREADY_CHECKED: set[Answer] = {
    (expected, functions)
    for name, (_, asserted) in _STATED.items()
    if name != "test_manual.py"
    for text, expected, functions in asserted
    if text == expected
}


def _presentation(text: str, expected: str) -> bool:
    return (text.startswith("TRUTH_TABLE(") and expected.startswith("[[")) or (
        "APPROX(" in text and "." in expected
    )


#: `test_simplify.py` leaves the default-context checks for these answers here.
ANSWERS: set[Answer] = {
    (expected, functions)
    for pairs, _ in _STATED.values()
    for _, expected, functions in pairs
}

#: If an answer also occurs as an ordinary result, it must simplify to itself.
FIXED_POINTS: set[Answer] = {
    (expected, functions)
    for pairs, _ in _STATED.values()
    for text, expected, functions in pairs
    if not _presentation(text, expected)
}


def test_the_pairs_are_found():
    """Catch a collector that silently stops finding the examples."""
    assert len(FIXED_POINTS - ALREADY_CHECKED) > 500
    assert ANSWERS - FIXED_POINTS


@pytest.mark.parametrize(
    ("expected", "functions"), sorted(FIXED_POINTS - ALREADY_CHECKED), ids=str
)
def test_an_expected_answer_simplifies_to_itself(expected, functions):
    assert simp(expected, state=declaring(*functions)) == expected


@pytest.mark.parametrize(("text", "functions"), sorted(ANSWERS - FIXED_POINTS), ids=str)
def test_a_presentation_entered_as_a_value_reaches_a_fixed_point(text, functions):
    state = declaring(*functions)
    value = simp(text, state=state)
    assert simp(value, state=state) == value
