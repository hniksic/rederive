"""Laying written text out on rows for the Author line and the clipboard."""

from pathlib import Path

import pytest

from rederive.model.session import Session
from rederive.syntax import DeriveSyntaxError, parse_expression, write_expression, written
from rederive.syntax.layout import laid_out

LIBRARY = Path(__file__).parent / "corpus" / "library-expressions.txt"


def layout(text, before=""):
    session = Session()
    node = parse_expression(text, session.state).node
    written_text, tree = written(node)
    return laid_out(written_text, tree, before)


def test_what_is_not_a_program_stays_on_one_row_however_long():
    # As the worksheet draws it, which clips a long row rather than breaking it.
    wide = "[" + ", ".join(["111111"] * 30) + "]"
    assert layout(wide) == wide
    assert layout("f(x) := " + wide) == "f(x) := " + wide


def test_a_program_is_laid_out_as_the_worksheet_shows_it():
    # The example from Derive 6's help on procedural programming, which displays it in
    # the same shape without the brackets and commas.
    rev = "Rev(v,w) := PROG(w:=[], LOOP(IF(v=[], RETURN w), w:=ADJOIN(FIRST(v),w), v:=REST(v)))"
    assert layout(rev) == (
        "Rev(v, w) :=\n"
        "  PROG(\n"
        "    w := [],\n"
        "    LOOP(\n"
        "      IF(v = [],\n"
        "        RETURN(w)),\n"
        "      w := ADJOIN(FIRST(v), w),\n"
        "      v := REST(v)))"
    )


def test_a_block_of_one_line_is_laid_out_however_short():
    # The worksheet draws `f(n) :=`, `Prog` and `RETURN n` on lines of their own.
    assert layout("f(n) := PROG(RETURN n)") == "f(n) :=\n  PROG(\n    RETURN(n))"
    assert layout("f(n) := PROG(LOOP(n))") == "f(n) :=\n  PROG(\n    LOOP(\n      n))"


def test_an_if_block_keeps_its_test_on_its_row_and_puts_each_clause_on_one():
    assert layout("f(n) := IF(n > 0, a, b)") == (
        "f(n) :=\n"
        "  IF(n > 0,\n"
        "    a,\n"
        "    b)"
    )


def test_an_if_that_exits_is_one_line_of_its_block():
    assert layout("f(n) := LOOP(IF(n > 9, exit), n := n + 1)") == (
        "f(n) :=\n"
        "  LOOP(\n"
        "    IF(n > 9, exit),\n"
        "    n := n + 1)"
    )


def test_a_program_outside_a_definition_is_the_call_it_is():
    # The worksheet draws these on one row, as calls.
    assert layout("PROG(a, LOOP(b, c))") == "PROG(a, LOOP(b, c))"
    assert layout("x := PROG(a, b)") == "x := PROG(a, b)"
    assert layout("f(n) := 1 + PROG(a, b)") == "f(n) := 1 + PROG(a, b)"
    # And so is an assignment's value in a program, which is not a statement.
    assert layout("f(n) := PROG(a := LOOP(b, c), a)") == (
        "f(n) :=\n"
        "  PROG(\n"
        "    a := LOOP(b, c),\n"
        "    a)"
    )


def test_a_part_of_a_program_keeps_the_shape_it_is_drawn_in():
    session = Session()
    node = parse_expression("f(n) := PROG(LOOP(a, b))", session.state).node
    text, tree = written(node)
    loop = tree.children[1].children[1]
    assert laid_out(text, loop, root=tree) == "LOOP(\n  a,\n  b)"
    # On its own, it is the call it is.
    assert laid_out(text, loop) == "LOOP(a, b)"


def test_rows_are_indented_from_the_row_the_text_continues():
    assert layout("f(n) := PROG(a, b)", before="x :=\n  IF(c, ") == (
        "f(n) :=\n"
        "    PROG(\n"
        "      a,\n"
        "      b)"
    )


def _library():
    for line in LIBRARY.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line


def test_laid_out_text_reads_back_as_the_same_expression():
    # Only blanks change, and a line break is a blank to the parser.
    session = Session()
    checked = broken = 0
    for line in _library():
        try:
            node = parse_expression(line, session.state).node
        except DeriveSyntaxError:
            continue
        text, tree = written(node)
        rows = laid_out(text, tree)
        assert write_expression(parse_expression(rows, session.state).node) == text
        checked += 1
        broken += "\n" in rows
    assert checked > 1000
    assert broken > 10
