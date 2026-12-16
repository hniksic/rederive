"""Breaking an expression across lines, for a page.

Tests may import from inside `rederive.display`; the rule against that applies to the
rest of the program.
"""

from __future__ import annotations

from rederive.display import DisplayOptions, render, wrap
from rederive.display.wrapping import CONTINUED, NESTED
from rederive.syntax import ParseState, parse_expression

DEFAULTS = DisplayOptions()


def wrapped(text: str, width: int) -> list[list[str]]:
    """Each line of `text` wrapped to `width`, as its rows with its indent."""
    node = parse_expression(text, ParseState()).node
    return [
        [" " * line.indent + row for row in line.rows]
        for line in wrap(node, DEFAULTS, width)
    ]


def flat(lines: list[list[str]]) -> list[str]:
    """One-row lines, each a string."""
    assert all(len(line) == 1 for line in lines)
    return [line[0] for line in lines]


def test_an_expression_that_fits_is_drawn_as_the_screen_draws_it():
    node = parse_expression("(x^2 + 1)/(x - 1)", ParseState()).node
    (line,) = wrap(node, DEFAULTS, 80)
    screen = render(node, DEFAULTS)
    assert line.rows == tuple(row.rstrip() for row in screen.lines)
    assert line.baseline == screen.baseline
    assert line.indent == 0


def test_a_sum_breaks_after_an_operator_and_goes_on_indented():
    """The operator ends the line, as Derive ends one, so the line reads as unfinished,
    and the next starts `CONTINUED` columns in."""
    assert flat(wrapped("a + b + c + d + e + f", 12)) == [
        "a + b + c +",
        " " * CONTINUED + "d + e + f",
    ]


def test_every_line_fits_where_a_break_can_be_found():
    text = " + ".join(f"x^{n}" for n in range(1, 30))
    for line in wrapped(text, 30):
        assert max(len(row) for row in line) <= 30


def test_nothing_is_lost_or_reordered_in_the_breaking():
    text = "a + b·c - d + f·(g + h) = k"
    whole = flat(wrapped(text, 80))[0]
    pieces = flat(wrapped(text, 10))
    assert len(pieces) > 1
    assert "".join(pieces).replace(" ", "") == whole.replace(" ", "")


def test_a_fraction_that_fits_on_a_line_is_never_broken():
    """A built-up quotient is one part: the break goes beside it."""
    assert wrapped("(a + b + c + d + e + f + g + h)/2 + 1", 34) == [
        [
            " a + b + c + d + e + f + g + h",
            "─────────────────────────────── +",
            "               2",
        ],
        [" " * CONTINUED + "1"],
    ]


def test_a_fraction_too_wide_for_a_line_is_drawn_linearly_and_broken():
    """As the screen draws a fraction linearly when it is too tall for the pane: then
    it breaks inside its parentheses like any other run."""
    assert flat(wrapped("(a + b + c + d + e + f + g + h)/2 + 1", 20)) == [
        "(a + b + c + d + e +",
        " " * (CONTINUED + NESTED) + "f + g + h)/2 + 1",
    ]


def test_only_the_outermost_fraction_too_wide_goes_linear():
    assert wrapped("(a/b + c/d + e/f + g/h + k/m)/2", 24) == [
        ["⎛ a     c     e     g", "⎜─── + ─── + ─── + ─── +", "⎝ b     d     f     h"],
        ["     k ⎞", "    ───⎟/2", "     m ⎠"],
    ]


def test_built_up_delimiters_are_drawn_on_each_line_as_tall_as_it():
    """A run between tall parentheses breaks inside them: the line it starts on gets
    the opening piece, the line it ends on the closing one, each as tall as the part
    of the run it holds."""
    assert wrapped("x + (a/b + c/d + e/f + g/h) + y", 20) == [
        ["    ⎛ a     c", "x + ⎜─── + ─── +", "    ⎝ b     d"],
        ["     e     g ⎞", "    ─── + ───⎟ + y", "     f     h ⎠"],
    ]


def test_an_exponent_goes_with_the_closing_delimiter_of_its_base():
    assert wrapped("(a/b + c/d + e/f + g/h + k/m)^2 + 1", 30) == [
        ["⎛ a     c     e     g", "⎜─── + ─── + ─── + ─── +", "⎝ b     d     f     h"],
        ["     k ⎞2", "    ───⎟  + 1", "     m ⎠"],
    ]


def test_an_absolute_value_breaks_with_a_rail_on_each_line():
    assert wrapped("ABS(a/b + c/d + e/f + g/h)", 20) == [
        ["│ a     c     e", "│─── + ─── + ─── +", "│ b     d     f"],
        ["     g │", "    ───│", "     h │"],
    ]


def test_a_break_outside_parentheses_comes_before_one_inside_them():
    """`x + 2·SIN(a + b + c) + d` breaks before `d`, not inside the call, since the
    line is more than half full there."""
    assert flat(wrapped("x + 2·SIN(a + b + c) + d", 22)) == [
        "x + 2·SIN(a + b + c) +",
        " " * CONTINUED + "d",
    ]


def test_parentheses_are_broken_inside_when_nothing_else_fits():
    lines = flat(wrapped("SIN(a + b + c + d + e + f + g + h)", 16))
    assert lines[0] == "SIN(a + b + c +"
    assert lines[-1].endswith(")")


def test_a_list_breaks_after_its_commas():
    assert flat(wrapped("[a, b, c, d, e, f, g]", 12)) == [
        "[a, b, c, d,",
        " " * (CONTINUED + NESTED) + "e, f, g]",
    ]


def test_a_continued_line_is_indented_by_the_groups_open_where_it_starts():
    """The lines of an argument line up, and those of a group inside it further in."""
    text = "COS(a + b + c + d + e + f + g + h + SIN(k + m + n + p + q + r + s + t))"
    assert flat(wrapped(text, 24)) == [
        "COS(a + b + c + d + e +",
        " " * (CONTINUED + NESTED) + "f + g + h +",
        " " * (CONTINUED + NESTED) + "SIN(k + m + n + p +",
        " " * (CONTINUED + 2 * NESTED) + "q + r + s + t))",
    ]


def test_an_argument_too_long_for_a_line_starts_its_own():
    """After the comma, however short the line, since it will be broken either way."""
    text = "IF(x = 0, a + b + c + d + e + f + g + h + k + m + n + p + q, y)"
    lines = flat(wrapped(text, 24))
    assert lines[0] == "IF(x = 0,"
    assert lines[1].startswith(" " * (CONTINUED + NESTED) + "a + b")


def test_a_line_never_holds_only_a_sign():
    """A negated part too wide for the line keeps its sign rather than leaving it
    alone at the start of a line."""
    for line in flat(wrapped("a + -(b + c + d + e + f + g)", 12)):
        assert line.strip() not in ("-", "- ")


def test_a_part_wider_than_a_line_widens_every_line():
    """An integral can't be broken. The rest fill the width it needs rather than the
    width asked for, and the caller draws the lines smaller."""
    lines = wrapped("INT(a + b + c + d + e + f + g + h + k, x) + 1 + 2 + 3 + 4 + 5", 12)
    widest = max(len(row) for line in lines for row in line)
    assert widest > 12
    assert len(lines) == 2
    assert lines[1] == [" " * CONTINUED + "1 + 2 + 3 + 4 + 5"]


def test_each_line_keeps_its_own_baseline():
    """A line of fractions and a line of plain terms are as tall as they need to be."""
    node = parse_expression("a/b + c/d + e + f + g + h + k", ParseState()).node
    lines = wrap(node, DEFAULTS, 20)
    assert [line.height for line in lines] == [3, 1]
    assert lines[0].baseline == 1
    assert lines[1].baseline == 0
